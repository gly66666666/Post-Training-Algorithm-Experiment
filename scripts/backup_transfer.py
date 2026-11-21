"""Publish immutable per-stage backups for the local companion to download immediately."""
import hashlib
import json
from pathlib import Path
import re
import time
import uuid
import zipfile

from backup_run import pack
from data_contracts import file_sha256, require
from training_runtime import write_json


def monitor_ready(output, session_id, max_age=90):
    path = Path(output) / 'local-monitor.json'
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value.get('session_id') == session_id and time.time() - path.stat().st_mtime <= max_age
    except (ValueError, OSError):
        return False


class Publisher:
    def __init__(self, root, output, session_id=None, mode='full'):
        self.root, self.output = Path(root).resolve(), Path(output).resolve()
        require(self.output.is_relative_to(self.root / 'outputs'), 'Output outside project')
        self.path = self.output / 'transfer-index.json'
        self.output.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.index = json.loads(self.path.read_text(encoding='utf-8'))
            require(session_id is None or self.index['session_id'] == session_id, 'Transfer session differs')
            require(self.index['backup_mode'] == mode, 'Backup mode changed')
        else:
            session_id = session_id or uuid.uuid4().hex
            require(re.fullmatch(r'[a-zA-Z0-9_-]{6,64}', session_id), 'Invalid transfer session')
            self.index = {'schema_version': 1, 'session_id': session_id, 'backup_mode': mode,
                          'training_finished': False, 'training_status': 'starting', 'artifacts': [], 'errors': []}
        self.folder = self.root / 'artifacts' / self.index['session_id']
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.index['training_finished']:
            self.index.update(attempt=self.index.get('attempt',1)+1,training_finished=False,training_status='resuming')
        self.index.setdefault('attempt',1)
        self.save()

    def save(self):
        self.index['updated_at_unix'] = time.time()
        write_json(self.path, self.index)

    def activity(self, stage):
        self.index['training_status']=stage
        self.save()

    def add(self, path, kind, stage):
        path = Path(path).resolve()
        require(path.is_relative_to(self.root) and path.is_file(), 'Artifact outside project or missing')
        checksum = path.with_name(path.name + '.sha256')
        require(checksum.is_file(), 'Artifact SHA256 sidecar missing')
        sha, filename = checksum.read_text(encoding='ascii').strip().split(None, 1)
        require(filename == path.name and re.fullmatch(r'[0-9a-f]{64}', sha), 'Artifact checksum differs')
        entry = {'id': hashlib.sha256((kind + ':' + stage).encode()).hexdigest()[:20], 'kind': kind, 'stage': stage,
                 'path': path.relative_to(self.root).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha}
        prior = next((a for a in self.index['artifacts'] if a['id'] == entry['id']), None)
        require(prior is None or prior == entry, 'Published artifact changed')
        if not prior:
            self.index['artifacts'].append(entry)
        self.save()
        print('[ready-for-local-download] ' + entry['path'], flush=True)
        return entry

    def _archive(self, name, *, includes=None, compact=False):
        path = self.folder / name
        require(not path.is_symlink(),'Archive path must not be a symlink')
        if path.exists():
            side = path.with_name(path.name + '.sha256')
            require(side.exists(), 'Completed archive lacks checksum; preserve and inspect it')
            require(side.read_text().split()[0] == file_sha256(path), 'Existing archive SHA differs')
            with zipfile.ZipFile(path) as z:
                require('BACKUP_MANIFEST.json' in z.namelist(), 'Existing archive manifest missing')
        else:
            pack(self.root, path, includes=includes, result_root=self.output,
                 compact=compact, restart_partial=True)
        return path

    def stage_model(self, stage, partial=False):
        if self.index['backup_mode'] != 'full':
            return
        require(re.fullmatch(r'[a-z0-9-]+', stage), 'Unsafe stage name')
        folder=self.output/'training'/stage
        require(partial or (folder/'export_verified.json').is_file(),'Only verified exports may be labelled a complete stage model')
        relative = folder.relative_to(self.root).as_posix()
        includes = [relative, (self.output / 'configs').relative_to(self.root).as_posix(), 'data/reading_zh_reviewed_v3']
        label=stage+'-partial' if partial else stage
        if partial and self.index['attempt']>1:label+='-attempt'+str(self.index['attempt'])
        path = self._archive('model-' + label + '.zip', includes=includes)
        return self.add(path, 'model', label)

    def diagnostics(self, stage):
        require(re.fullmatch(r'[a-z0-9-]+', stage), 'Unsafe diagnostic name')
        if self.index['attempt']>1:stage+='-attempt'+str(self.index['attempt'])
        path = self._archive('results-' + stage + '.zip', compact=True)
        return self.add(path, 'results', stage)

    def finish(self, status):
        # Recover completed stages even when a parity/probe exception interrupted the caller.
        if self.index['backup_mode'] == 'full':
            for folder in sorted((self.output / 'training').glob('*')):
                if any(p.is_file() and p.suffix in ('.safetensors','.pt','.pth') for p in folder.rglob('*')):
                    try:
                        self.stage_model(folder.name,partial=not (folder/'export_verified.json').is_file())
                    except Exception as exc:
                        self.index['errors'].append(folder.name + ': ' + str(exc))
        self.diagnostics('final')
        self.index.update(training_status=status, training_finished=True,
                          delivery_status='awaiting_local_verification')
        self.save()
        return {'results': [a['path'] for a in self.index['artifacts'] if a['kind'] == 'results'],
                'models': [a['path'] for a in self.index['artifacts'] if a['kind'] == 'model'],
                'models_error': '; '.join(self.index['errors']) or None,
                'delivery_status': 'awaiting_local_verification', 'source_model_backup_required': False,
                'instance_shutdown_automatic': False}
