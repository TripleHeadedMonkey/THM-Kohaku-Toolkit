import path from 'path';


export function toolkitDbPath() {
  const configured = process.env.KOHAKU_TOOLKIT_DB_PATH?.trim();
  if (configured && !path.isAbsolute(configured)) {
    throw new Error('The Toolkit database path must be absolute.');
  }
  return configured || path.resolve(process.cwd(), '..', 'aitk_db.db');
}

export function toolkitDbUrl() {
  return process.env.KOHAKU_TOOLKIT_DB_PATH?.trim() ? "file:" + toolkitDbPath().split(path.sep).join("/") : undefined;
}
