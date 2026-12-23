import { TextInput, Checkbox, NumberInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';
import DataComponentSelector from './DataComponentSelector';
import SubjectBoostOptions from './SubjectBoostOptions';
type Props = {
  dataset: JobConfig['config']['process'][number]['datasets'][number];
  i: number;
  setJobConfig: (value: any, key: string) => void;
  jobConfig: JobConfig;
  isMoss: boolean;
  officialMossEdit: boolean;
};

export default function DatasetMaskOptions({ dataset, i, setJobConfig, jobConfig, isMoss, officialMossEdit }: Props) {
  return (
    <>
      {isMoss && !officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && <div className="mb-4">
        <DataComponentSelector kind="mask" label="Automatic local mask provider" selected={dataset.mask_component} values={dataset.mask_component_params}
          setSelected={(value,params) => setJobConfig({...dataset,mask_component:value,mask_component_params:params}, `config.process[0].datasets[${i}]`)}
          setField={(name,value) => setJobConfig(value, `config.process[0].datasets[${i}].mask_component_params.${name}`)} />
        {dataset.mask_component && <NumberInput label="Custom mask minimum weight" min={0} max={1}
          value={dataset.mask_min_value ?? .1}
          onChange={value=>setJobConfig(value ?? .1,`config.process[0].datasets[${i}].mask_min_value`)} />}
      </div>}
      {jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && (
        <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-3">
          <div>
            <Checkbox
              label="Use Image Alpha as Mask"
              checked={dataset.alpha_mask ?? false}
              onChange={value => setJobConfig(
                { ...dataset, alpha_mask: value, mask_path: value ? null : dataset.mask_path,
                  invert_mask: value || dataset.mask_path ? dataset.invert_mask : false,
                  kohaku_aitk_mask_blur: value || dataset.mask_path ? dataset.kohaku_aitk_mask_blur : false },
                `config.process[0].datasets[${i}]`,
              )}
            />
            {!dataset.alpha_mask && <TextInput
            label="External Mask Folder"
            value={dataset.mask_path ?? ''}
            docKey="datasets.external_mask"
            onChange={value => setJobConfig(
              { ...dataset, mask_path: value || null, invert_mask: value ? dataset.invert_mask : false,
                kohaku_aitk_mask_blur: value ? dataset.kohaku_aitk_mask_blur : false },
              `config.process[0].datasets[${i}]`,
            )}
            placeholder="Optional: folder with masks matching training-image names"
          />}
          </div>
          {(dataset.mask_path || dataset.alpha_mask) && <div>
            <NumberInput
              label="Mask Minimum Weight"
              value={dataset.mask_min_value ?? 0.1}
              min={0}
              max={1}
              onChange={value => setJobConfig(value ?? 0.1, `config.process[0].datasets[${i}].mask_min_value`)}
            />
            <Checkbox
              label="Invert Mask"
              checked={dataset.invert_mask ?? false}
              onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].invert_mask`)}
            />
            <Checkbox
              label="AI Toolkit Random Mask Blur"
              checked={dataset.kohaku_aitk_mask_blur ?? false}
              onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].kohaku_aitk_mask_blur`)}
            />
          </div>}
        </div>
      )}
      {isMoss && !officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && (
        <SubjectBoostOptions dataset={dataset} index={i} set={setJobConfig} />
      )}
      {isMoss && !officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && (
        <fieldset className="mb-4 rounded border border-gray-600 p-3">
          <legend className="px-1 text-sm font-medium">AI Element Boost (experimental)</legend>
          <p className="text-xs text-gray-400">
            <span tabIndex={0}
              title="Experimental and subject to improvement. Automatic masks are not perfect: they can miss details or include the wrong area. The full image still trains.">
              About experimental masks ⓘ
            </span>
          </p>
          <p className="text-xs text-gray-400">Optional. Use a cache prepared with Qwen before training. The full caption and image are kept even when no mask passes.</p>
          <TextInput label="Prepared AI Element Boost Cache Folder"
            value={dataset.kohaku_qwen_mask_cache ?? ''}
            placeholder="Optional: folder created by prepare_ai_element_boost.py"
            onChange={value => setJobConfig(value || undefined, `config.process[0].datasets[${i}].kohaku_qwen_mask_cache`)} />
          {dataset.kohaku_qwen_mask_cache && <NumberInput label="Weight Outside the Boosted Area"
            value={dataset.kohaku_qwen_mask_floor ?? 0.75}
            min={0.01} max={1}
            onChange={value => setJobConfig(value ?? 0.75, `config.process[0].datasets[${i}].kohaku_qwen_mask_floor`)} />}
        </fieldset>
      )}
    </>
  );
}
