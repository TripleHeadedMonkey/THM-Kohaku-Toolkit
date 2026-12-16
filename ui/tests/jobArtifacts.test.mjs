import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { listJobArtifacts, resolveDownloadPath } from '../src/server/jobArtifacts.ts';

test('lists downloadable exports, not private trainer state', () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'thm-downloads-'));
  try {
    const training = path.join(base, 'output');
    const datasets = path.join(base, 'datasets');
    const job = path.join(training, 'demo');
    const write = (file) => {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, 'fixture');
      return file;
    };
    const final = write(path.join(job, 'export', 'demo % test.safetensors'));
    const step = write(path.join(job, 'checkpoints', 'step_00000010', 'export', 'demo.safetensors'));
    const older = write(path.join(job, 'checkpoints', 'step_00000002', 'export', 'demo.safetensors'));
    const legacy = write(path.join(job, 'legacy.safetensors'));
    const optimizer = write(path.join(job, 'checkpoints', 'step_00000010', 'optim.pt'));
    const trainable = write(path.join(job, 'checkpoints', 'step_00000010', 'trainable.safetensors'));
    const zipped = write(path.join(job, 'samples.zip'));
    const dataset = write(path.join(datasets, 'image.png'));
    const sibling = write(path.join(base, 'output_other', 'foreign.safetensors'));
    assert.deepEqual(listJobArtifacts(training, 'demo').map(({path}) => path), [final, step, older, legacy]);
    assert.equal(listJobArtifacts(training, 'demo')[1].label, 'Step 10 · demo.safetensors');
    for (const filename of [final, step, older, legacy, zipped, dataset]) {
      assert.equal(resolveDownloadPath(datasets, training, filename), fs.realpathSync(filename));
    }
    for (const filename of [trainable, optimizer, sibling, training + '/demo/../demo/legacy.safetensors']) {
      assert.equal(resolveDownloadPath(datasets, training, filename), null);
    }
    assert.deepEqual(listJobArtifacts(training, '../output_other'), []);
    if (process.platform !== 'win32') {
      const linked = path.join(job, 'export', 'link.safetensors');
      fs.symlinkSync(sibling, linked);
      fs.symlinkSync(path.dirname(step), path.join(job, 'checkpoints', 'step_00000002', 'export-alias'), 'dir');
      const linkedJob = path.join(training, 'other');
      fs.symlinkSync(job, linkedJob, 'dir');
      const aliasRoot = path.join(base, 'configured-output');
      fs.symlinkSync(training, aliasRoot, 'dir');
      assert.equal(resolveDownloadPath(datasets, training, linked), null);
      assert.equal(resolveDownloadPath(datasets, training, path.join(linkedJob, 'legacy.safetensors')), null);
      assert.deepEqual(listJobArtifacts(training, 'other'), []);
      assert.deepEqual(listJobArtifacts(training, 'demo').map(({path}) => path), [final, step, older, legacy]);
      const alias = path.join(aliasRoot, 'demo', 'legacy.safetensors');
      assert.equal(resolveDownloadPath(datasets, aliasRoot, alias), fs.realpathSync(legacy));
      assert.equal(resolveDownloadPath(datasets, aliasRoot, legacy), fs.realpathSync(legacy));
    }
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});
