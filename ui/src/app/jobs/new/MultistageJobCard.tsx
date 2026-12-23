import Card from '@/components/Card';
import { Checkbox } from '@/components/formInputs';
import { FormGroup } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
};

export default function MultistageJobCard({ jobConfig, setJobConfig }: Props) {
  return (
    <Card title="Multistage">
      <FormGroup label="Stages to Train" docKey={'model.multistage'}>
        <Checkbox
          label="High Noise"
          checked={jobConfig.config.process[0].model.model_kwargs?.train_high_noise || false}
          onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_high_noise')}
        />
        <Checkbox
          label="Low Noise"
          checked={jobConfig.config.process[0].model.model_kwargs?.train_low_noise || false}
          onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_low_noise')}
        />
      </FormGroup>
      <NumberInput
        label="Switch Every"
        value={jobConfig.config.process[0].train.switch_boundary_every}
        onChange={value => setJobConfig(value, 'config.process[0].train.switch_boundary_every')}
        placeholder="eg. 1"
        docKey={'train.switch_boundary_every'}
        min={1}
        required
      />
    </Card>
  );
}
