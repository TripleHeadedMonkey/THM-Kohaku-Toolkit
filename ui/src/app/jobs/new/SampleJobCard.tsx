import { objectCopy } from '@/utils/basic';
import Card from '@/components/Card';
import PreviewPromptRow from './PreviewPromptRow';
import { X } from 'lucide-react';
import SampleControlImage from '@/components/SampleControlImage';
import { TextInput } from '@/components/formInputs';
import { SelectInput } from '@/components/formInputs';
import { Checkbox } from '@/components/formInputs';
import { FormGroup } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import FirstSampleForm from './FirstSampleForm';
import SampleSigmaField from './SampleSigmaField';
import type { JobConfig } from '@/types';
import type { ModelArch } from './options';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  modelArch: ModelArch;
  isVideoModel: boolean;
  officialMossEdit: boolean;
};

export default function SampleJobCard({ jobConfig, setJobConfig, modelArch, isVideoModel, officialMossEdit }: Props) {
  return (
    <Card title="Sample">
      {jobConfig.config.process[0].model.arch?.split(':')[0] === 'moss_image' && (
        <FirstSampleForm
          officialEdit={officialMossEdit}
          regular={jobConfig.config.process[0].sample}
          preset={jobConfig.config.process[0].first_sample}
          samplingDisabled={jobConfig.config.process[0].train.disable_sampling}
          onChange={value => setJobConfig(value, 'config.process[0].first_sample')}
        />
      )}
      <div
        className={
          isVideoModel
            ? 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6'
            : 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6'
        }
      >
        <div>
          <NumberInput
            label="Sample Every"
            value={jobConfig.config.process[0].sample.sample_every}
            onChange={value => setJobConfig(value, 'config.process[0].sample.sample_every')}
            placeholder="eg. 250"
            min={1}
            required
          />
          <NumberInput label="Start periodic previews at update" min={0}
            value={jobConfig.config.process[0].sample.sample_start_step ?? 0}
            onChange={value => setJobConfig(value ?? 0, 'config.process[0].sample.sample_start_step')} />
          <SelectInput
            label="Sampler"
            className="pt-2"
            value={jobConfig.config.process[0].sample.sampler}
            onChange={value => setJobConfig(value, 'config.process[0].sample.sampler')}
            options={[
              { value: 'flowmatch', label: 'FlowMatch' },
              { value: 'ddpm', label: 'DDPM' },
            ]}
          />
          <NumberInput
            label="Guidance Scale"
            value={jobConfig.config.process[0].sample.guidance_scale}
            onChange={value => setJobConfig(value, 'config.process[0].sample.guidance_scale')}
            placeholder="eg. 1.0"
            className="pt-2"
            min={0}
            required
          />
          <NumberInput
            label="Sample Steps"
            value={jobConfig.config.process[0].sample.sample_steps}
            onChange={value => setJobConfig(value, 'config.process[0].sample.sample_steps')}
            placeholder="eg. 1"
            className="pt-2"
            min={1}
            required
          />
          <SampleSigmaField value={jobConfig.config.process[0].sample.sigmas}
            onChange={value => setJobConfig(value, 'config.process[0].sample.sigmas')} />
          <SelectInput label="Preview file format" className="pt-2"
            value={jobConfig.config.process[0].sample.format ?? 'png'}
            options={[{value:'png',label:'PNG (sampler metadata)'},{value:'jpg',label:'JPEG'},{value:'webp',label:'WebP'}]}
            onChange={value => setJobConfig(value, 'config.process[0].sample.format')} />
        </div>
        <div>
          <NumberInput
            label="Width"
            value={jobConfig.config.process[0].sample.width}
            onChange={value => setJobConfig(value, 'config.process[0].sample.width')}
            placeholder="eg. 1024"
            min={0}
            required
          />
          <NumberInput
            label="Height"
            value={jobConfig.config.process[0].sample.height}
            onChange={value => setJobConfig(value, 'config.process[0].sample.height')}
            placeholder="eg. 1024"
            className="pt-2"
            min={0}
            required
          />
          {isVideoModel && (
            <div>
              <NumberInput
                label="Num Frames"
                value={jobConfig.config.process[0].sample.num_frames}
                onChange={value => setJobConfig(value, 'config.process[0].sample.num_frames')}
                placeholder="eg. 0"
                className="pt-2"
                min={0}
                required
              />
              <NumberInput
                label="FPS"
                value={jobConfig.config.process[0].sample.fps}
                onChange={value => setJobConfig(value, 'config.process[0].sample.fps')}
                placeholder="eg. 0"
                className="pt-2"
                min={0}
                required
              />
            </div>
          )}
        </div>

        <div>
          <NumberInput
            label="Seed"
            value={jobConfig.config.process[0].sample.seed}
            onChange={value => setJobConfig(value, 'config.process[0].sample.seed')}
            placeholder="eg. 0"
            min={0}
            required
          />
          <Checkbox
            label="Walk Seed"
            className="pt-4 pl-2"
            checked={jobConfig.config.process[0].sample.walk_seed}
            onChange={value => setJobConfig(value, 'config.process[0].sample.walk_seed')}
          />
        </div>
        <div>
          <FormGroup label="Advanced Sampling" className="pt-2">
            <div>
              <Checkbox
                label="Skip First Sample"
                className="pt-4"
                checked={jobConfig.config.process[0].train.skip_first_sample || false}
                onChange={value => {
                  setJobConfig(value, 'config.process[0].train.skip_first_sample');
                  // cannot do both, so disable the other
                  if (value) {
                    setJobConfig(false, 'config.process[0].train.force_first_sample');
                  }
                }}
              />
            </div>
            <div>
              <Checkbox
                label="Force First Sample"
                className="pt-1"
                checked={jobConfig.config.process[0].train.force_first_sample || false}
                docKey={'train.force_first_sample'}
                onChange={value => {
                  setJobConfig(value, 'config.process[0].train.force_first_sample');
                  // cannot do both, so disable the other
                  if (value) {
                    setJobConfig(false, 'config.process[0].train.skip_first_sample');
                  }
                }}
              />
            </div>
            <div>
              <Checkbox
                label="Disable Sampling"
                className="pt-1"
                checked={jobConfig.config.process[0].train.disable_sampling || false}
                onChange={value => {
                  setJobConfig(value, 'config.process[0].train.disable_sampling');
                  // cannot do both, so disable the other
                  if (value) {
                    setJobConfig(false, 'config.process[0].train.force_first_sample');
                  }
                }}
              />
            </div>
          </FormGroup>
        </div>
      </div>
      <FormGroup label={`Sample Prompts (${jobConfig.config.process[0].sample.samples.length})`} className="pt-2">
        <div></div>
      </FormGroup>
      {jobConfig.config.process[0].sample.samples.map((sample, i) => (
        <PreviewPromptRow key={i} sample={sample} i={i} jobConfig={jobConfig} setJobConfig={setJobConfig} modelArch={modelArch} isVideoModel={isVideoModel} officialMossEdit={officialMossEdit} />
      ))}
      <button
        type="button"
        onClick={() =>
          setJobConfig(
            [...jobConfig.config.process[0].sample.samples, { prompt: '' }],
            'config.process[0].sample.samples',
          )
        }
        className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
      >
        Add Prompt
      </button>
    </Card>
  );
}
