"""Vault learned parameters and records from the results directory, then purge it.

User instruction 2026-11-28: keep what was learned (records and trained parameters)
and discard everything else. Stages:

  plan    read-only classification and size report
  build   copy keepers into a new vault directory (never modifies the source)
  verify  re-hash the vault against its manifest
  purge   delete the source directory contents; dry run unless --apply, and only
          after a fresh verification, an unchanged-source check and a typed confirmation

Kept: parameter NPZ/pickle/msgpack files (content-addressed, so copies dedupe) that are
either referenced by hash in repository documents (tier A) or have checkpoint-like
names and parameter-like contents (tier B); every other non-array file, compressed
into one tar.gz per run (gif files excluded). Discarded: simulation arrays,
per-candidate optimizer evaluations (tier C) and any parameter-like file over the size cap.
Active runs (own-user argv naming the source directory) block build and purge.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

from scripts.clean_results_storage import BASE, PARAM_KEYS, RAW_KEYS, process_runs

REPO = Path(__file__).resolve().parents[1]
TIER_B_NAME = re.compile(r'best|final|selected|winner|parent|origin|initial|baseline|checkpoint|actor|network|optimizer|rng|cma|coordinates|search_state|parameter', re.I)
HEX = re.compile(r'(?<![0-9A-Fa-f])([0-9a-f]{8,64})(?![0-9A-Fa-f])')
PARAM_EXT = ('.npz', '.pkl', '.msgpack')
SKIP_RECORD_EXT = ('.gif',)
MANIFEST_EXCLUDED = {'MANIFEST.jsonl', 'MANIFEST.sha256', 'VERIFIED.json', 'PURGE_JOURNAL.jsonl'}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def documented_hashes(repo):
    """Hex tokens (8..64 chars) in repository documents, grouped by length."""
    tokens = set()
    for folder, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__', 'node_modules')]
        for name in files:
            if name.endswith(('.md', '.json', '.txt')):
                try:
                    tokens.update(HEX.findall((Path(folder)/name).read_text(errors='ignore')))
                except OSError:
                    continue
    by_length = {}
    for token in tokens:
        by_length.setdefault(len(token), set()).add(token)
    return by_length


def is_documented(sha, by_length):
    return any(sha[:n] in tokens for n, tokens in by_length.items())


def npz_is_simulation(path):
    """Same content rule as the storage cleaner: array keys, not file names."""
    try:
        with zipfile.ZipFile(path) as archive:
            keys = {Path(name).stem for name in archive.namelist() if name.endswith('.npy')}
    except (OSError, zipfile.BadZipFile):
        return False
    return bool(keys & RAW_KEYS) and not any(PARAM_KEYS.search(k) for k in keys)


def scan(base, handler, workers, log=lambda message: None, interval=10.):
    """Walk base without following symlinks, handling each directory on a thread pool.

    The walk is limited by per-file and per-directory disk latency, so many directories are
    listed and handled concurrently. handler(folder, symlinks, files) receives sorted names of
    symlinks (to files or directories) and regular files in one directory and returns a result;
    results come back ordered by folder path. Any error aborts the scan (fail closed).
    """
    def work(folder):
        symlinks, files, subdirs = [], [], []
        with os.scandir(folder) as listing:
            for item in listing:
                if item.is_symlink():
                    symlinks.append(item.name)
                elif item.is_dir(follow_symlinks=False):
                    subdirs.append(item.name)
                else:
                    files.append(item.name)
        return folder, subdirs, handler(folder, sorted(symlinks), sorted(files)), len(symlinks)+len(files)

    results = []
    scanned = 0
    last_log = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        pending = {pool.submit(work, base)}
        while pending:
            finished, pending = wait(pending, timeout=interval, return_when=FIRST_COMPLETED)
            for future in finished:
                folder, subdirs, result, count = future.result()
                results.append((str(folder), result))
                scanned += count
                pending.update(pool.submit(work, folder/name) for name in subdirs)
            if time.monotonic()-last_log >= interval:
                last_log = time.monotonic()
                log(f'{scanned} files classified, {len(pending)} directories queued')
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    results.sort(key=lambda item: item[0])
    return [result for _, result in results]


def classify_file(path, rel, cap_bytes, by_length, full_documented):
    """Return (entry, bytes_hashed, documented_full_hash_or_None) for one regular file."""
    stat = path.stat()
    entry = dict(rel=rel, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    name = path.name
    lower = name.lower()
    hashed = 0
    seen = None
    if lower.endswith(PARAM_EXT):
        like = bool(TIER_B_NAME.search(name))
        if stat.st_size > cap_bytes:
            entry.update(kind='discard', why='oversize_param_like' if like else 'array')
        elif lower.endswith('.npz') and npz_is_simulation(path):
            # Cheap key check first: simulation arrays are never hashed or kept.
            entry.update(kind='discard', why='simulation')
        else:
            hashed = stat.st_size
            sha = digest(path)
            entry['sha256'] = sha
            if sha in full_documented:
                seen = sha
            if is_documented(sha, by_length):
                entry.update(kind='param', tier='A')
            elif lower.endswith(('.pkl', '.msgpack')) or (like and not npz_is_simulation(path)):
                entry.update(kind='param', tier='B')
            else:
                entry.update(kind='discard', why='tier_c')
    elif lower.endswith(SKIP_RECORD_EXT):
        entry.update(kind='discard', why='gif')
    else:
        entry.update(kind='record')
    return entry, hashed, seen


def classify(base, repo, cap_bytes, log=lambda message: None, workers=16):
    """Return (entries, summary). Entry kinds: param, record, discard, symlink."""
    by_length = documented_hashes(repo)
    full_documented = set(by_length.get(64, ()))
    lock = threading.Lock()
    total_hashed = [0]

    def handler(folder, symlinks, files):
        entries = [dict(rel=str((folder/name).relative_to(base)), kind='symlink', size=0, mtime_ns=0) for name in symlinks]
        seen_here = set()
        for name in files:
            path = folder/name
            entry, hashed, seen = classify_file(path, str(path.relative_to(base)), cap_bytes, by_length, full_documented)
            entries.append(entry)
            if hashed:
                with lock:
                    total_hashed[0] += hashed
            if seen:
                seen_here.add(seen)
        return entries, seen_here

    parts = scan(base, handler, workers, log=lambda m: log(f'{m}, {total_hashed[0]/2**30:.1f} GiB hashed'))
    entries = sorted((entry for part, _ in parts for entry in part), key=lambda e: e['rel'])
    seen_full = set().union(*(seen for _, seen in parts)) if parts else set()
    summary = dict(
        files=len(entries),
        documented_full_hashes=len(full_documented),
        documented_full_hashes_found=len(seen_full),
        documented_full_hashes_missing=sorted(full_documented - seen_full),
    )
    return entries, summary


def top_level(rel):
    parts = Path(rel).parts
    return parts[0] if len(parts) > 1 else '_toplevel'


def report(entries, base):
    groups = Counter()
    sizes = Counter()
    for entry in entries:
        key = entry['kind'] if entry['kind'] != 'param' else 'param tier ' + entry['tier']
        if entry['kind'] == 'discard':
            key = 'discard ' + entry['why']
        groups[key] += 1
        sizes[key] += entry['size']
    for key in sorted(groups):
        print(f'{sizes[key]/2**30:10.2f} GiB {groups[key]:8d} files  {key}')
    unique = {}
    for entry in entries:
        if entry['kind'] == 'param':
            unique[entry['sha256']] = entry['size']
    print(f'parameter files after content dedup: {len(unique)} unique, {sum(unique.values())/2**30:.3f} GiB')
    for tier in ('A', 'B'):
        sample = [e['rel'] for e in entries if e['kind'] == 'param' and e['tier'] == tier][:6]
        for rel in sample:
            print(f'  sample tier {tier}: {rel}')
    oversize = [e for e in entries if e['kind'] == 'discard' and e['why'] == 'oversize_param_like']
    for entry in sorted(oversize, key=lambda e: -e['size'])[:8]:
        print(f"  oversize parameter-like (discarded): {entry['size']/2**20:.0f} MiB {entry['rel']}")
    symlinks = [e['rel'] for e in entries if e['kind'] == 'symlink']
    if symlinks:
        print(f'{len(symlinks)} symlinks (targets are NOT vaulted), e.g. {symlinks[:3]}')


def write_jsonl(path, rows, compressed=False):
    opener = (lambda p: gzip.open(p, 'wt')) if compressed else (lambda p: open(p, 'w'))
    with opener(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True)+'\n')
        stream.flush()


def check_no_active(base):
    active = process_runs(base)
    if active:
        sys.exit('Refusing: active processes reference ' + ', '.join(sorted(str(p) for p in active)))


def build(base, vault, repo, cap_bytes, allow_same_device=False, add_params=False, workers=16):
    """Build a new vault, or with add_params add newly qualifying parameter files to an existing one.

    The amendment path never recompresses records: it refuses unless the source still has exactly
    the records the original build archived, and it leaves VERIFIED.json removed until re-verified.
    """
    base = base.resolve()
    vault = vault.resolve()
    if base == vault or base in vault.parents or vault in base.parents:
        sys.exit('Vault must be outside the results directory')
    if add_params:
        if not (vault/'MANIFEST.jsonl').exists() or not (vault/'summary.json').exists():
            sys.exit('--add-params needs an existing built vault')
    elif vault.exists() and any(vault.iterdir()):
        sys.exit(f'Vault {vault} exists and is not empty')
    vault.mkdir(parents=True, exist_ok=True)
    if not allow_same_device and vault.stat().st_dev == base.stat().st_dev:
        sys.exit('Vault is on the same filesystem as the results; pass --allow-same-device to accept this')
    check_no_active(base)
    started = time.time()
    entries, summary = classify(base, repo, cap_bytes, log=lambda m: print(m, file=sys.stderr, flush=True), workers=workers)
    groups = {}
    for entry in entries:
        if entry['kind'] == 'record':
            groups.setdefault(top_level(entry['rel']), []).append(entry)
    if add_params:
        old = json.loads((vault/'summary.json').read_text())
        if {name: len(rows) for name, rows in groups.items()} != old['record_groups']:
            sys.exit('Source records differ from the original build; rebuild the vault instead of amending it')
        old_manifest = {row['path']: row for row in map(json.loads, (vault/'MANIFEST.jsonl').read_text().splitlines())}
        previous_unique = old['unique_param_files']
        if (vault/'VERIFIED.json').exists():
            (vault/'VERIFIED.json').unlink()      # the amended vault must be verified again
    write_jsonl(vault/'inventory.jsonl.gz', entries, compressed=True)

    params = {}
    for entry in entries:
        if entry['kind'] == 'param':
            row = params.setdefault(entry['sha256'], dict(sha256=entry['sha256'], size=entry['size'], tier=entry['tier'],
                                                          ext=Path(entry['rel']).suffix.lower(), paths=[]))
            row['paths'].append(entry['rel'])
            if entry['tier'] == 'A':
                row['tier'] = 'A'
    (vault/'params').mkdir(exist_ok=True)
    for sha, row in sorted(params.items()):
        source = base/row['paths'][0]
        target = vault/'params'/(sha+row['ext'])
        if add_params and target.exists():
            continue        # content-addressed: same name means same content
        temporary = target.with_name(target.name+'.tmp')
        shutil.copyfile(source, temporary)
        if digest(temporary) != sha:
            sys.exit(f'Copy of {source} does not match its hash; the file changed during the build')
        os.replace(temporary, target)
    write_jsonl(vault/'params_index.jsonl', params.values())

    if add_params:
        record_counts = old['record_groups']
    else:
        (vault/'records').mkdir()
        record_counts = {}
        for name, rows in sorted(groups.items()):
            with tarfile.open(vault/'records'/(name+'.tar.gz'), 'w:gz', compresslevel=4) as tar:
                for row in rows:
                    tar.add(base/row['rel'], arcname=row['rel'], recursive=False)
            record_counts[name] = len(rows)

    kinds = Counter(e['kind'] for e in entries)
    fields = dict(
        base=str(base), size_cap_bytes=cap_bytes, repo=str(repo),
        kinds=dict(kinds), unique_param_files=len(params), record_groups=record_counts,
        discarded_bytes=sum(e['size'] for e in entries if e['kind'] == 'discard'),
        discarded_by_reason=dict(Counter(e['why'] for e in entries if e['kind'] == 'discard')),
    )
    if add_params:
        old.update(fields)
        old.setdefault('amendments', []).append(dict(
            utc=now(), added_unique_param_files=len(params)-previous_unique, note='keep patterns broadened',
            tier_b_pattern=TIER_B_NAME.pattern))
        summary = old
    else:
        summary.update(fields, built_utc=now(), build_seconds=round(time.time()-started, 1))
    (vault/'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    (vault/'VAULT_README.txt').write_text(
        'Learned parameters and records vaulted from the results directory (user instruction 2026-11-28).\n'
        'params/<sha256>.<ext>: content-addressed parameter files; params_index.jsonl lists original paths and tiers.\n'
        'records/<run>.tar.gz: every non-array file of that run (gif files excluded).\n'
        'inventory.jsonl.gz: every source file with size, mtime and classification.\n'
        'Simulation arrays and per-candidate optimizer evaluations were not kept; raw evidence from them is unavailable.\n'
        'MANIFEST.jsonl/MANIFEST.sha256 hash every vault file; run `python -m scripts.vault_results verify`.\n'
        'summary.json "amendments" lists later additions of parameter files (records were not rebuilt).\n')
    # Parameter files are content-addressed and record archives are unchanged in an amendment, so
    # their manifest hashes are reused; `verify` re-hashes every file regardless.
    reuse = {path: row for path, row in old_manifest.items()
             if path.startswith(('params/', 'records/'))} if add_params else None
    write_manifest(vault, reuse)
    print(f'Vault {"amended" if add_params else "built"}: {vault} ({sum(1 for _ in vault.rglob("*"))} paths); '
          'next: verify, copy off-machine, then purge')


def write_manifest(vault, reuse=None):
    rows = []
    for path in sorted(vault.rglob('*')):
        if path.is_file() and path.name not in MANIFEST_EXCLUDED:
            rel = str(path.relative_to(vault))
            size = path.stat().st_size
            known = (reuse or {}).get(rel)
            rows.append(dict(path=rel, size=size, sha256=known['sha256'] if known and known['size'] == size else digest(path)))
    write_jsonl(vault/'MANIFEST.jsonl', rows)
    (vault/'MANIFEST.sha256').write_text(digest(vault/'MANIFEST.jsonl')+'\n')


def verify(vault):
    vault = vault.resolve()
    manifest = vault/'MANIFEST.jsonl'
    if not manifest.exists() or not (vault/'MANIFEST.sha256').exists():
        sys.exit('No manifest in vault')
    manifest_hash = digest(manifest)
    if manifest_hash != (vault/'MANIFEST.sha256').read_text().strip():
        sys.exit('MANIFEST.jsonl does not match MANIFEST.sha256')
    listed = set()
    problems = []
    total = 0
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        path = vault/row['path']
        listed.add(row['path'])
        if not path.is_file() or path.stat().st_size != row['size'] or digest(path) != row['sha256']:
            problems.append(row['path'])
        total += row['size']
    extra = sorted(str(p.relative_to(vault)) for p in vault.rglob('*')
                   if p.is_file() and p.name not in MANIFEST_EXCLUDED and str(p.relative_to(vault)) not in listed)
    summary = json.loads((vault/'summary.json').read_text())
    for name, count in summary['record_groups'].items():
        try:
            with tarfile.open(vault/'records'/(name+'.tar.gz')) as tar:
                if sum(1 for _ in tar) != count:
                    problems.append(f'records/{name}.tar.gz member count')
        except (OSError, tarfile.TarError):
            problems.append(f'records/{name}.tar.gz unreadable')
    if problems or extra:
        sys.exit(f'Vault verification FAILED: bad={problems[:10]} extra={extra[:10]}')
    (vault/'VERIFIED.json').write_text(json.dumps(dict(verified_utc=now(), manifest_sha256=manifest_hash,
                                                       files=len(listed), bytes=total), indent=1))
    print(f'Vault verified: {len(listed)} files, {total/2**30:.3f} GiB, manifest {manifest_hash[:12]}')
    return manifest_hash


def unchanged_source(base, vault, workers=16):
    """Return source paths that are new or modified since the build inventory."""
    with gzip.open(vault/'inventory.jsonl.gz', 'rt') as stream:
        known = {row['rel']: (row['size'], row['mtime_ns'], row['kind']) for row in map(json.loads, stream)}

    def handler(folder, symlinks, files):
        changed = []
        for name in symlinks:
            rel = str((folder/name).relative_to(base))
            if rel not in known or known[rel][2] != 'symlink':
                changed.append(rel)
        for name in files:
            path = folder/name
            rel = str(path.relative_to(base))
            stat = path.stat()
            if known.get(rel, (None, None))[:2] != (stat.st_size, stat.st_mtime_ns):
                changed.append(rel)
        return changed

    return sorted(rel for part in scan(base, handler, workers) for rel in part)


def purge(base, vault, confirm, apply, workers=16):
    base = base.resolve()
    vault = vault.resolve()
    manifest_hash = verify(vault)
    check_no_active(base)
    changed = unchanged_source(base, vault, workers)
    if changed:
        sys.exit(f'Refusing: {len(changed)} source files are new or changed since the build, e.g. {changed[:10]}')
    children = sorted(base.iterdir())
    with gzip.open(vault/'inventory.jsonl.gz', 'rt') as stream:
        total = sum(e['size'] for e in map(json.loads, stream))
    print(f'{len(children)} top-level entries, {total/2**30:.2f} GiB would be deleted from {base}')
    if not apply:
        print(f'DRY RUN: nothing deleted. To delete: purge --apply --confirm-delete {manifest_hash[:12]}')
        return
    if confirm != manifest_hash[:12]:
        sys.exit(f'--confirm-delete must equal {manifest_hash[:12]}')
    journal = vault/'PURGE_JOURNAL.jsonl'
    with open(journal, 'a') as stream:
        for child in children:
            stream.write(json.dumps(dict(event='start', path=str(child), utc=now()))+'\n'); stream.flush(); os.fsync(stream.fileno())
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)
            stream.write(json.dumps(dict(event='deleted', path=str(child), utc=now()))+'\n'); stream.flush(); os.fsync(stream.fileno())
    print(f'Purged {len(children)} entries from {base}; journal {journal}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('plan', 'build', 'verify', 'purge'))
    p.add_argument('--base', type=Path, default=BASE)
    p.add_argument('--vault', type=Path)
    p.add_argument('--repo', type=Path, default=REPO)
    p.add_argument('--max-param-mb', type=float, default=100.)
    p.add_argument('--allow-same-device', action='store_true')
    p.add_argument('--add-params', action='store_true', help='build: add newly qualifying parameter files to an existing vault')
    p.add_argument('--workers', type=int, default=16, help='concurrent directory scans (disk-latency bound)')
    p.add_argument('--apply', action='store_true')
    p.add_argument('--confirm-delete')
    a = p.parse_args(argv)
    base = a.base.expanduser().resolve()
    if a.stage != 'verify' and (not base.is_dir() or base in (Path('/'), Path.home())):
        p.error('--base must be an existing results directory')
    if a.stage != 'plan' and a.vault is None:
        p.error('--vault is required')
    cap = int(a.max_param_mb*2**20)
    if a.stage == 'plan':
        entries, summary = classify(base, a.repo, cap, log=lambda m: print(m, file=sys.stderr, flush=True), workers=a.workers)
        report(entries, base)
        print(f"documented 64-hex hashes: {summary['documented_full_hashes_found']} found in results, "
              f"{len(summary['documented_full_hashes_missing'])} not present")
        for sha in summary['documented_full_hashes_missing'][:20]:
            print('  not found:', sha[:12])
        return
    import fcntl
    with open(f'/tmp/r-elegans-vault-{os.getuid()}.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.stage == 'build':
            build(base, a.vault, a.repo, cap, a.allow_same_device, a.add_params, a.workers)
        elif a.stage == 'verify':
            verify(a.vault)
        else:
            purge(base, a.vault, a.confirm_delete, a.apply, a.workers)


if __name__ == '__main__':
    main()
