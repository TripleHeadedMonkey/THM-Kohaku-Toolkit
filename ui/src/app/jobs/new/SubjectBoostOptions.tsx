import { Checkbox, NumberInput } from '@/components/formInputs';
import type { ProcessConfig } from '@/types';
import tested from '../../../../../backend/signed_subject_preset.json';

type Props = {
  dataset: ProcessConfig['datasets'][number];
  index: number;
  set: (value: unknown, path: string) => void;
};

export default function SubjectBoostOptions({ dataset, index, set }: Props) {
  const path = `config.process[0].datasets[${index}]`;
  return (
    <fieldset className="mb-4 rounded border border-gray-600 p-3">
      <legend className="px-1 text-sm font-medium">Subject Boost (preview)</legend>
      <Checkbox label="Automatically boost named subjects"
        checked={dataset.kohaku_subject_boost ?? false}
        onChange={value => set(value, path + '.kohaku_subject_boost')} />
      <p className="text-xs text-gray-400">
        Finds named subjects and prepares masks with configured local models before training.
        Unnamed or uncertain subjects skip the regional boost; the original image still trains normally.
        This is not Face Boost or a prepared AI Element Boost cache.
      </p>
      <button type="button" className="rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
        onClick={() => set({
          ...dataset, kohaku_subject_boost: true,
          kohaku_subject_boost_strength: tested.subject_boost.strength,
        }, path)}>
        Apply tested Subject Boost preset
      </button>
      {dataset.kohaku_subject_boost && <NumberInput label="Extra subject-region loss weight"
        value={dataset.kohaku_subject_boost_strength ?? tested.subject_boost.strength}
        min={0.01} max={1}
        onChange={value => set(value ?? tested.subject_boost.strength, path + '.kohaku_subject_boost_strength')} />}
    </fieldset>
  );
}
