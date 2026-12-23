import Card from '@/components/Card';
import { TextInput } from '@/components/formInputs';
import { SelectInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  runId: string | null;
  gpuIDs: string | null;
  setGpuIDs: (value: string | null) => void;
  gpuList: any;
  disableSections: string[];
};

export default function JobJobCard({ jobConfig, setJobConfig, runId, gpuIDs, setGpuIDs, gpuList, disableSections }: Props) {
  return (
    <Card title="Job">
      <TextInput
        label="Training Name"
        value={jobConfig.config.name}
        docKey="config.name"
        onChange={value => setJobConfig(value, 'config.name')}
        placeholder="Enter training name"
        disabled={runId !== null}
        required
      />
      <SelectInput
        label="GPU ID"
        value={`${gpuIDs}`}
        docKey="gpuids"
        onChange={value => setGpuIDs(value)}
        options={gpuList.map((gpu: any) => ({ value: `${gpu.index}`, label: `#${gpu.index} ${gpu.name}` }))}
      />
      {disableSections.includes('trigger_word') ? null : (
        <TextInput
          label="Trigger Word"
          value={jobConfig.config.process[0].trigger_word || ''}
          docKey="config.process[0].trigger_word"
          onChange={(value: string | null) => {
            if (value?.trim() === '') {
              value = null;
            }
            setJobConfig(value, 'config.process[0].trigger_word');
          }}
          placeholder=""
          required
        />
      )}
      {(jobConfig.config.process[0].trigger_word || jobConfig.config.process[0].datasets?.some(dataset => dataset.trigger_word)) && <label className="flex items-center gap-2 text-sm mt-2">
        <input type="checkbox" checked={jobConfig.config.process[0].preserve_trigger_on_caption_dropout !== false}
          onChange={event => setJobConfig(event.target.checked, 'config.process[0].preserve_trigger_on_caption_dropout')} />
        Keep trigger word when a caption is dropped
      </label>}
    </Card>
  );
}
