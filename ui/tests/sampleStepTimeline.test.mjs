import assert from 'node:assert/strict';
import test from 'node:test';
import { adjacentNativeSample, sampleStepTimeline } from '../src/components/sampleStepTimeline.ts';

const sample = (step, slot = '001', parent = 'job/samples') =>
  `${parent}/step_${String(step).padStart(8, '0')}/${slot}.png`;

test('sorts sparse steps for the same sample slot and job only', () => {
  const current = sample(7);
  const found = sampleStepTimeline(current, [
    sample(20), sample(4, '000'), current, sample(1), sample(4, '001', 'other/samples'),
    sample(60, '001', 'job/first-samples'), sample(20),
  ]);
  assert.deepEqual(found.map(x => x.step), [1, 7, 20]);
  assert.equal(found[1].path, current);
});

test('normalizes Windows separators and ignores non-step preview files', () => {
  const current = 'H:/' + sample(7);
  const prior = ('H:/' + sample(1)).replaceAll('/', '\\');
  assert.deepEqual(sampleStepTimeline(current, [prior, current, 'H:/job/samples/image.png']),
                   [{ path: prior, step: 1 }, { path: current, step: 7 }]);
  assert.deepEqual(sampleStepTimeline('other.png', [current]), []);
});

test('supports native JPEG and WebP output without crossing an incomplete row', () => {
  const current = sample(7, '001').replace('.png', '.webp');
  const earlier = sample(1, '001').replace('.png', '.jpg');
  const right = sample(7, '003').replace('.png', '.jpeg');
  const paths = [sample(4, '002'), earlier, current, right, sample(9)];
  assert.deepEqual(sampleStepTimeline(current, paths).map(row => row.step), [1, 7, 9]);
  assert.equal(adjacentNativeSample(current, paths, -1), null);
  assert.equal(adjacentNativeSample(current, paths, 1), right);
  assert.equal(adjacentNativeSample(right, paths, 1), null);
});