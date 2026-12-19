import path from 'path';
export const TOOLKIT_ROOT = path.resolve('@', '..', '..');
export const defaultTrainFolder = path.join(TOOLKIT_ROOT, process.env.KOHAKU_MOSS_ACCELERATOR === 'xpu' && process.env.KOHAKU_TOOLKIT_DB_PATH ? 'output-xpu' : 'output');
export const defaultDatasetsFolder = path.join(TOOLKIT_ROOT, 'datasets');
export const defaultDataRoot = path.join(TOOLKIT_ROOT, 'data');
