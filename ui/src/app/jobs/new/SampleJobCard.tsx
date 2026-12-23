import { objectCopy } from '@/utils/basic';
import Card from '@/components/Card';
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
        <div key={i} className="rounded-lg pl-4 pr-1 mb-4 bg-gray-950">
          <div className="flex items-center space-x-2">
            <div className="flex-1">
              <div className="flex">
                <div className="flex-1">
                  <TextInput
                    label={`Prompt`}
                    value={sample.prompt}
                    onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].prompt`)}
                    placeholder="Enter prompt"
                    required
                  />
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mt-2">
                    <TextInput
                      label={`Width`}
                      value={sample.width ? `${sample.width}` : ''}
                      onChange={value => {
                        // remove any non-numeric characters
                        value = value.replace(/\D/g, '');
                        if (value === '') {
                          // remove the key from the config if empty
                          let newConfig = objectCopy(jobConfig);
                          if (newConfig.config.process[0].sample.samples[i]) {
                            delete newConfig.config.process[0].sample.samples[i].width;
                            setJobConfig(
                              newConfig.config.process[0].sample.samples,
                              'config.process[0].sample.samples',
                            );
                          }
                        } else {
                          const intValue = parseInt(value);
                          if (!isNaN(intValue)) {
                            setJobConfig(intValue, `config.process[0].sample.samples[${i}].width`);
                          } else {
                            console.warn('Invalid width value:', value);
                          }
                        }
                      }}
                      placeholder={`${jobConfig.config.process[0].sample.width} (default)`}
                    />
                    <TextInput
                      label={`Height`}
                      value={sample.height ? `${sample.height}` : ''}
                      onChange={value => {
                        // remove any non-numeric characters
                        value = value.replace(/\D/g, '');
                        if (value === '') {
                          // remove the key from the config if empty
                          let newConfig = objectCopy(jobConfig);
                          if (newConfig.config.process[0].sample.samples[i]) {
                            delete newConfig.config.process[0].sample.samples[i].height;
                            setJobConfig(
                              newConfig.config.process[0].sample.samples,
                              'config.process[0].sample.samples',
                            );
                          }
                        } else {
                          const intValue = parseInt(value);
                          if (!isNaN(intValue)) {
                            setJobConfig(intValue, `config.process[0].sample.samples[${i}].height`);
                          } else {
                            console.warn('Invalid height value:', value);
                          }
                        }
                      }}
                      placeholder={`${jobConfig.config.process[0].sample.height} (default)`}
                    />
                    <TextInput
                      label={`Seed`}
                      value={sample.seed ? `${sample.seed}` : ''}
                      onChange={value => {
                        // remove any non-numeric characters
                        value = value.replace(/\D/g, '');
                        if (value === '') {
                          // remove the key from the config if empty
                          let newConfig = objectCopy(jobConfig);
                          if (newConfig.config.process[0].sample.samples[i]) {
                            delete newConfig.config.process[0].sample.samples[i].seed;
                            setJobConfig(
                              newConfig.config.process[0].sample.samples,
                              'config.process[0].sample.samples',
                            );
                          }
                        } else {
                          const intValue = parseInt(value);
                          if (!isNaN(intValue)) {
                            setJobConfig(intValue, `config.process[0].sample.samples[${i}].seed`);
                          } else {
                            console.warn('Invalid seed value:', value);
                          }
                        }
                      }}
                      placeholder={`${jobConfig.config.process[0].sample.walk_seed ? jobConfig.config.process[0].sample.seed + i : jobConfig.config.process[0].sample.seed} (default)`}
                    />
                    <TextInput
                      label={`LoRA Scale`}
                      value={sample.network_multiplier != null ? `${sample.network_multiplier}` : ''}
                      onChange={value => {
                        // remove any non-numeric, - or . characters
                        value = value.replace(/[^0-9.-]/g, '');
                        if (value === '') {
                          // remove the key from the config if empty
                          let newConfig = objectCopy(jobConfig);
                          if (newConfig.config.process[0].sample.samples[i]) {
                            delete newConfig.config.process[0].sample.samples[i].network_multiplier;
                            setJobConfig(
                              newConfig.config.process[0].sample.samples,
                              'config.process[0].sample.samples',
                            );
                          }
                        } else {
                          // set it as a string
                          setJobConfig(value, `config.process[0].sample.samples[${i}].network_multiplier`);
                          return;
                        }
                      }}
                      placeholder={`1.0 (default)`}
                    />
                  </div>
                  {!isVideoModel && <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-2">
                    <TextInput label="Negative prompt override" value={sample.neg ?? ''}
                      placeholder="Inherit job negative prompt"
                      onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].neg`)} />
                    <NumberInput label="Guidance override" min={0} value={sample.guidance_scale ?? null}
                      placeholder={`${jobConfig.config.process[0].sample.guidance_scale} (default)`}
                      onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].guidance_scale`)} />
                    <NumberInput label="Sampling steps override" min={1} value={sample.sample_steps ?? null}
                      placeholder={`${jobConfig.config.process[0].sample.sample_steps} (default)`}
                      onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].sample_steps`)} />
                    <SampleSigmaField label="Sigma override" value={sample.sigmas}
                      onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].sigmas`)} />
                  </div>}
                </div>
                {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && (
                  <FormGroup label="Control Images" className="pt-2 ml-4">
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2 mt-2 mt-2">
                      {['ctrl_img_1', 'ctrl_img_2', 'ctrl_img_3'].map((ctrlKey, ctrl_idx) => (
                        <SampleControlImage
                          key={ctrlKey}
                          instruction={`Add Control Image ${ctrl_idx + 1}`}
                          className=""
                          src={sample[ctrlKey as keyof typeof sample] as string}
                          onNewImageSelected={imagePath => {
                            if (!imagePath) {
                              let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                              delete newSamples[i][ctrlKey as keyof typeof sample];
                              setJobConfig(newSamples, 'config.process[0].sample.samples');
                            } else {
                              setJobConfig(imagePath, `config.process[0].sample.samples[${i}].${ctrlKey}`);
                            }
                          }}
                        />
                      ))}
                    </div>
                  </FormGroup>
                )}
                {modelArch?.additionalSections?.includes('sample.ctrl_img') && (
                  <SampleControlImage
                    className="mt-6 ml-4"
                    src={sample.ctrl_img}
                    onNewImageSelected={imagePath => {
                      if (!imagePath) {
                        let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                        delete newSamples[i].ctrl_img;
                        setJobConfig(newSamples, 'config.process[0].sample.samples');
                      } else {
                        setJobConfig(imagePath, `config.process[0].sample.samples[${i}].ctrl_img`);
                      }
                    }}
                  />
                )}
              </div>
              <div className="pb-4"></div>
            </div>
            <div>
              <button
                type="button"
                onClick={() =>
                  setJobConfig(
                    jobConfig.config.process[0].sample.samples.filter((_, index) => index !== i),
                    'config.process[0].sample.samples',
                  )
                }
                className="rounded-full p-1 text-sm"
              >
                <X />
              </button>
            </div>
          </div>
        </div>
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
