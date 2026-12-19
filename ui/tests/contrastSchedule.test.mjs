import assert from 'node:assert/strict';
import test from 'node:test';
import { contrastScheduleError, editableContrastRows } from '../src/app/jobs/new/contrastSchedule.ts';

const base = 'moss_image:base';
test('legacy and scalar jobs need no schedule; valid keyframes retain their payload', () => {
  for (const raw of [undefined, null, []]) assert.equal(contrastScheduleError(raw, false, 'moss_image:base_edit'), undefined);
  const points = [[0, 1.5], [50, 1.25], [100, 1]];
  assert.equal(contrastScheduleError(points, true, base), undefined);
  assert.deepEqual(editableContrastRows(points), points);
});
test('rejects missing fields, duplicate steps, malformed rows and out-of-range strengths', () => {
  for (const raw of [[[0, null]], [[0, 1], [null, 1]], [[0, 1], [0, 1]], [[1, 1]],
    [[0, 11]], [[0, NaN]], [[0, '1']], [[0, 1], [0.5, 2]], [[0, 1], [Infinity, 1]], '[[0,1]]',
    [[0]], Array.from({ length: 65 }, (_, step) => [step, 1])]) {
    assert.ok(contrastScheduleError(raw, true, base), JSON.stringify(raw));
  }
  assert.deepEqual(editableContrastRows([[0, null]]), [[0, null]]);
  assert.equal(editableContrastRows([[0, '1']]), undefined);
});
test('an active schedule requires enabled positive contrast and ordinary Base', () => {
  assert.match(contrastScheduleError([[0, 1]], false, base), /Enable positive/);
  assert.match(contrastScheduleError([[0, 1]], true, 'moss_image:base_edit'), /MOSS Base/);
});
