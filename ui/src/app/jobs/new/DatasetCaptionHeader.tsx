import { TextInput, Checkbox, NumberInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';
import DataComponentSelector from './DataComponentSelector';
import SubjectBoostOptions from './SubjectBoostOptions';
type Props = {
  dataset: JobConfig['config']['process'][number]['datasets'][number];
  i: number;
  setJobConfig: (value: any, key: string) => void;
  customDataAllowed: boolean;
};

export default function DatasetCaptionHeader({ dataset, i, setJobConfig, customDataAllowed }: Props) {
  return (
    <>
      {customDataAllowed && <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-3">
        <DataComponentSelector kind="dataset" label="Dataset source" selected={dataset.dataset_component} values={dataset.dataset_component_params}
          setSelected={(value,params) => setJobConfig({...dataset,dataset_component:value,dataset_component_params:params}, `config.process[0].datasets[${i}]`)}
          setField={(name,value) => setJobConfig(value, `config.process[0].datasets[${i}].dataset_component_params.${name}`)} />
        <DataComponentSelector kind="caption" label="Caption template" selected={dataset.caption_component} values={dataset.caption_component_params}
          setSelected={(value,params) => setJobConfig({...dataset,caption_component:value,caption_component_params:params}, `config.process[0].datasets[${i}]`)}
          setField={(name,value) => setJobConfig(value, `config.process[0].datasets[${i}].caption_component_params.${name}`)} />
      </div>}
      <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-3">
        <TextInput label="Caption file extension" value={dataset.caption_ext || 'txt'}
          onChange={value => setJobConfig(value || '', `config.process[0].datasets[${i}].caption_ext`)} />
        <TextInput label="Dataset trigger word (optional)" value={dataset.trigger_word ?? ''}
          onChange={value => setJobConfig(value || null, `config.process[0].datasets[${i}].trigger_word`)} />
        <label className="text-sm flex flex-col gap-1"><span>Random triggers (one per line)</span>
          <textarea className="rounded border border-gray-600 bg-gray-800 px-2 py-1" value={typeof dataset.random_triggers === 'string' ? dataset.random_triggers : (dataset.random_triggers ?? []).join('\n')}
            onChange={event => setJobConfig(typeof dataset.random_triggers === 'string' ? event.target.value : event.target.value.split('\n'), `config.process[0].datasets[${i}].random_triggers`)} />
        </label>
        <NumberInput label="Maximum random triggers" value={dataset.random_triggers_max ?? 1}
          onChange={value => setJobConfig(value ?? 1, `config.process[0].datasets[${i}].random_triggers_max`)} />
        {dataset.caption_ext?.replace(/^\./, '').toLowerCase() === 'json' &&
          <Checkbox label="Use short JSON captions when available"
            checked={dataset.use_short_captions ?? false}
            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].use_short_captions`)} />}
      </div>
    </>
  );
}
