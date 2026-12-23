import Card from '@/components/Card';
import { SelectInput } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
};

export default function SaveJobCard({ jobConfig, setJobConfig }: Props) {
  return (
    <Card title="Save">
      <SelectInput label="Export Format" value={jobConfig.config.process[0].save.save_format}
        onChange={value => setJobConfig(value, 'config.process[0].save.save_format')}
        options={[{value:'comfy', label:'ComfyUI'}, {value:'diffusers', label:'Diffusers (not yet supported)'}]} />
      <SelectInput
        label="Data Type"
        value={jobConfig.config.process[0].save.dtype}
        onChange={value => setJobConfig(value, 'config.process[0].save.dtype')}
        options={[
          { value: 'bf16', label: 'BF16' },
          { value: 'fp16', label: 'FP16' },
          { value: 'fp32', label: 'FP32' },
        ]}
      />
      <NumberInput
        label="Save Every"
        value={jobConfig.config.process[0].save.save_every}
        onChange={value => setJobConfig(value, 'config.process[0].save.save_every')}
        placeholder="eg. 250"
        min={1}
        required
      />
      <NumberInput
        label="Max Step Saves to Keep"
        value={jobConfig.config.process[0].save.max_step_saves_to_keep}
        onChange={value => setJobConfig(value, 'config.process[0].save.max_step_saves_to_keep')}
        placeholder="eg. 4"
        min={1}
        required
      />
    </Card>
  );
}
