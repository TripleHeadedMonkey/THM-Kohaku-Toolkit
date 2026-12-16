import fs from 'node:fs';
import path from 'node:path';

type ArtifactKind = 'legacy' | 'final' | 'checkpoint';
type ArtifactInfo = { kind: ArtifactKind; label: string };

export function relativeInside(root: string, target: string): string | null {
  const relative = path.relative(root, target);
  return relative && relative !== '..' && !relative.startsWith('..' + path.sep) && !path.isAbsolute(relative)
    ? relative
    : null;
}

export function artifactInfo(parts: string[]): ArtifactInfo | null {
  const name = parts.at(-1);
  if (!name || !name.toLowerCase().endsWith('.safetensors')) return null;
  if (parts.length === 1) return { kind: 'legacy', label: name };
  if (parts.length === 2 && parts[0] === 'export') return { kind: 'final', label: 'Final export · ' + name };
  if (parts.length === 4 && parts[0] === 'checkpoints' && /^step_\d+$/.test(parts[1]) && parts[2] === 'export') {
    return { kind: 'checkpoint', label: 'Step ' + parts[1].slice(5).replace(/^0+(?=\d)/, '') + ' · ' + name };
  }
  return null;
}

function safeStat(file: string) {
  try {
    const stat = fs.lstatSync(file);
    return stat.isSymbolicLink() ? null : stat;
  } catch (error) {
    if (['ENOENT', 'ENOTDIR'].includes((error as NodeJS.ErrnoException).code ?? '')) return null;
    throw error;
  }
}

function entries(dir: string) {
  if (!safeStat(dir)?.isDirectory()) return [];
  try {
    return fs.readdirSync(dir, { withFileTypes: true });
  } catch (error) {
    if (['ENOENT', 'ENOTDIR'].includes((error as NodeJS.ErrnoException).code ?? '')) return [];
    throw error;
  }
}

export function listJobArtifacts(trainingRoot: string, jobName: string) {
  if (!jobName || jobName === '.' || jobName === '..' || /[/\\]/.test(jobName)) return [];
  const root = path.resolve(trainingRoot);
  const jobFolder = path.join(root, jobName);
  if (!safeStat(jobFolder)?.isDirectory()) return [];

  const realRoot = fs.realpathSync(root);
  const files: Array<{ path: string; size: number; label: string; kind: ArtifactKind }> = [];
  function append(parts: string[]) {
    const dir = path.join(jobFolder, ...parts);
    for (const entry of entries(dir)) {
      if (!entry.isFile()) continue;
      const info = artifactInfo([...parts, entry.name]);
      if (!info) continue;
      const file = path.join(dir, entry.name);
      const stat = safeStat(file);
      if (!stat?.isFile() || !relativeInside(realRoot, fs.realpathSync(file))) continue;
      files.push({ path: file, size: stat.size, ...info });
    }
  }

  append(['export']);
  const steps = entries(path.join(jobFolder, 'checkpoints'))
    .filter(entry => entry.isDirectory() && /^step_\d+$/.test(entry.name))
    .sort((a, b) => b.name.localeCompare(a.name, undefined, { numeric: true }));
  for (const step of steps) append(['checkpoints', step.name, 'export']);
  append([]);
  return files;
}

function insideRoot(root: string, target: string) {
  const absolute = path.resolve(root);
  const real = fs.existsSync(absolute) ? fs.realpathSync(absolute) : absolute;
  return { absolute, real, relative: relativeInside(absolute, target) ?? relativeInside(real, target) };
}

export function resolveDownloadPath(datasetRoot: string, trainingRoot: string, requested: string) {
  if (!path.isAbsolute(requested) || requested.split(/[\\/]/).includes('..') || requested.includes('\0')) return null;
  const target = path.resolve(requested);
  const training = insideRoot(trainingRoot, target);
  const dataset = training.relative ? null : insideRoot(datasetRoot, target);
  const allowed = training.relative ? training : dataset;
  if (!allowed?.relative) return null;
  const parts = allowed.relative.split(path.sep);
  if (training.relative) {
    const rest = parts.slice(1);
    // The samples ZIP is used by the existing preview download button.
    if (!artifactInfo(rest) && !(rest.length === 1 && rest[0] === 'samples.zip')) return null;
  }

  let current = allowed.real;
  for (const [index, part] of parts.entries()) {
    current = path.join(current, part);
    const stat = safeStat(current);
    if (!stat || !(index === parts.length - 1 ? stat.isFile() : stat.isDirectory())) return null;
  }
  const realFile = fs.realpathSync(current);
  if (!relativeInside(allowed.real, realFile)) return null;
  if (!training.relative && relativeInside(training.real, realFile)) return null;
  return realFile;
}
