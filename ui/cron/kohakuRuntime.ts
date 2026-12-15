import os from 'os';
import path from 'path';

/** Host-level configuration: never take the executable or root from the job JSON. */
export function kohakuPython(
  env: Readonly<Record<string, string | undefined>> = process.env,
  platform: NodeJS.Platform = process.platform,
  home: string = os.homedir()
): string {
  const paths = platform === 'win32' ? path.win32 : path.posix;
  const explicit = env.KOHAKU_MOSS_PYTHON?.trim();
  const root = env.KOHAKU_MOSS_HOME?.trim() ||
    paths.join(home, 'KohakuMossTrainer');
  if (explicit) {
    if (!paths.isAbsolute(explicit)) throw new Error('KOHAKU_MOSS_PYTHON must be an absolute Python executable path');
    return explicit;
  }
  if (!paths.isAbsolute(root)) throw new Error('KOHAKU_MOSS_HOME must be an absolute native trainer directory');
  return platform === 'win32'
    ? paths.join(root, '.venv', 'Scripts', 'python.exe')
    : paths.join(root, '.venv', 'bin', 'python');
}
