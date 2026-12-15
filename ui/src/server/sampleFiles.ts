import fs from 'fs';
import path from 'path';

// Kohaku stores individual previews in samples/step_XXXXXXXX/NNN.png;
// AI Toolkit stores them directly under samples. Never follow directory symlinks.
export function sampleFiles(root: string): string[] {
  if (!fs.existsSync(root)) return [];
  const result: string[] = [];
  for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
    if (entry.isFile() && /\.(png|jpe?g|webp|mp4|mp3|wav)$/i.test(entry.name) && entry.name !== 'grid.png') {
      result.push(path.join(root, entry.name));
    } else if (entry.isDirectory() && /^step_\d{8}$/.test(entry.name)) {
      const folder = path.join(root, entry.name);
      const slots = new Map<string, { file: string; modified: number }>();
      for (const item of fs.readdirSync(folder, { withFileTypes: true })) {
        if (!item.isFile() || !/^\d{3}\.(png|jpe?g|webp)$/i.test(item.name)) continue;
        const file = path.join(folder, item.name);
        const key = item.name.slice(0, 3);
        const modified = fs.statSync(file).mtimeMs;
        if (modified > (slots.get(key)?.modified ?? -Infinity)) slots.set(key, { file, modified });
      }
      result.push(...Array.from(slots.values(), entry => entry.file));
    }
  }
  return result.sort();
}

export function firstSampleFiles(root: string): string[] {
  const folder = path.join(root, 'first_sample');
  // Keep startup layouts separate because they can use a different row count.
  if (!fs.lstatSync(folder, { throwIfNoEntry: false })?.isDirectory()) return [];
  return sampleFiles(folder);
}
