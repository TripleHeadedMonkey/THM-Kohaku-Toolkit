import Card from '@/components/Card';
import { TextInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
};

export default function SliderJobCard({ jobConfig, setJobConfig }: Props) {
  return (
    <Card title="Slider">
      <TextInput
        label="Target Class"
        className=""
        value={jobConfig.config.process[0].slider?.target_class ?? ''}
        onChange={value => setJobConfig(value, 'config.process[0].slider.target_class')}
        placeholder="eg. person"
      />
      <TextInput
        label="Positive Prompt"
        className=""
        value={jobConfig.config.process[0].slider?.positive_prompt ?? ''}
        onChange={value => setJobConfig(value, 'config.process[0].slider.positive_prompt')}
        placeholder="eg. person who is happy"
      />
      <TextInput
        label="Negative Prompt"
        className=""
        value={jobConfig.config.process[0].slider?.negative_prompt ?? ''}
        onChange={value => setJobConfig(value, 'config.process[0].slider.negative_prompt')}
        placeholder="eg. person who is sad"
      />
      <TextInput
        label="Anchor Class"
        className=""
        value={jobConfig.config.process[0].slider?.anchor_class ?? ''}
        onChange={value => setJobConfig(value, 'config.process[0].slider.anchor_class')}
        placeholder=""
      />
    </Card>
  );
}
