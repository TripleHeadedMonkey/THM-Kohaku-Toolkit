import { groupedModelOptions } from './options';
import Card from '@/components/Card';
import { handleModelArchChange } from './utils';
import { IoFlaskSharp } from 'react-icons/io5';
import { enableArcEditProfile } from './arcEditProfile';
import { TextInput } from '@/components/formInputs';
import { SelectInput } from '@/components/formInputs';
import { Checkbox } from '@/components/formInputs';
import { FormGroup } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import { SliderInput } from '@/components/formInputs';
import KohakuOptions from './KohakuOptions';
import type { JobConfig } from '@/types';
import type { ModelArch } from './options';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  runId: string | null;
  modelArch: ModelArch;
  officialMossEdit: boolean;
  mossProcess: JobConfig['config']['process'][number];
  intelProfile: boolean;
  arcEdit: boolean;
};

export default function ModelJobCard({ jobConfig, setJobConfig, runId, modelArch, officialMossEdit, mossProcess, intelProfile, arcEdit }: Props) {
  return (
    <Card title="Model">
      <KohakuOptions group="model" jobConfig={jobConfig} setJobConfig={setJobConfig} />
      {officialMossEdit && <div className="mt-2 rounded bg-gray-900 p-3">
        <p className="text-sm text-gray-400">Control folders match the target filename without its extension.
          {arcEdit ? ' Intel XPU Edit uses cached conditioning and requires both fixed control images for every target.' : ' Start with batch one, frozen 9B and both caches off.'}</p>
        {(intelProfile || arcEdit) && <div className="mt-2 space-y-1">
          <Checkbox label="Intel XPU Edit LoRA (experimental)" checked={arcEdit}
            disabled={Boolean(runId) || !intelProfile} onChange={enabled => {
              if (enabled) {
                setJobConfig(enableArcEditProfile(mossProcess), 'config.process[0]');
              } else {
                const options = {...mossProcess.kohaku_options};
                delete options.ARC_XPU_EDIT;
                setJobConfig(options, 'config.process[0].kohaku_options');
              }
            }} />
          <p className="text-xs text-gray-400">Applies a 128px LoRA starter recipe, with two fixed control folders,
            plain PyTorch, CPU conditioning and system-memory offloading. Choose BF16 model weights
            and a local frozen 9B text encoder. In-training previews are disabled for this profile.</p>
        </div>}
        <Checkbox label="AI Toolkit text-only cached dropout"
          checked={jobConfig.config.process[0].model.model_kwargs?.dropout_text_only === true}
          onChange={value => setJobConfig(value,'config.process[0].model.model_kwargs.dropout_text_only')} />
        <p className="text-xs text-gray-400">A dropped cached caption uses plain text or the trigger. The latent references remain active.</p>
        <Checkbox label="Isolate edit reference attention" checked={jobConfig.config.process[0].model.model_kwargs?.kv_cache !== false}
          onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.kv_cache')} />
      </div>}
      {jobConfig.config.process[0].model.arch?.split(':')[0] === 'moss_image' && (
        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
          <NumberInput label="Maximum encoded text tokens" min={16} max={32768} placeholder="Trainer default"
            value={jobConfig.config.process[0].model.model_kwargs?.max_text_length}
            onChange={value => setJobConfig(value ?? undefined, 'config.process[0].model.model_kwargs.max_text_length')} />
          <NumberInput label="Preview sigma shift" min={0.001} placeholder="Trainer default"
            value={jobConfig.config.process[0].model.model_kwargs?.sample_shift}
            onChange={value => setJobConfig(value ?? undefined, 'config.process[0].model.model_kwargs.sample_shift')} />
        </div>
      )}
      <SelectInput
        label="Model Architecture"
        value={jobConfig.config.process[0].model.arch}
        onChange={value => {
          handleModelArchChange(jobConfig.config.process[0].model.arch, value, jobConfig, setJobConfig);
        }}
        options={groupedModelOptions}
      />
      <TextInput
        label="Name or Path"
        value={jobConfig.config.process[0].model.name_or_path}
        docKey="config.process[0].model.name_or_path"
        onChange={(value: string | null) => {
          if (value?.trim() === '') {
            value = null;
          }
          setJobConfig(value, 'config.process[0].model.name_or_path');
        }}
        placeholder="Local path, Hugging Face repo ID, or model page link"
        required
      />
      {modelArch?.additionalSections?.includes('model.assistant_lora_path') && (
        <TextInput
          label="Training Adapter Path"
          value={jobConfig.config.process[0].model.assistant_lora_path ?? ''}
          docKey="config.process[0].model.assistant_lora_path"
          onChange={(value: string | undefined) => {
            if (value?.trim() === '') {
              value = undefined;
            }
            setJobConfig(value, 'config.process[0].model.assistant_lora_path');
          }}
          placeholder=""
        />
      )}
      {modelArch?.additionalSections?.includes('model.low_vram') && (
        <FormGroup label="Options">
          <Checkbox
            label="Low VRAM"
            checked={jobConfig.config.process[0].model.low_vram}
            onChange={value => setJobConfig(value, 'config.process[0].model.low_vram')}
          />
        </FormGroup>
      )}
      {modelArch?.additionalSections?.includes('model.qie.match_target_res') && (
        <Checkbox
          label="Match Target Res"
          docKey="model.qie.match_target_res"
          checked={jobConfig.config.process[0].model.model_kwargs.match_target_res}
          onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.match_target_res')}
        />
      )}
      {modelArch?.additionalSections?.includes('model.layer_offloading') && (
        <>
          <Checkbox
            label={
              <>
                Layer Offloading <IoFlaskSharp className="inline text-yellow-500" name="Experimental" />{' '}
              </>
            }
            checked={jobConfig.config.process[0].model.layer_offloading || false}
            onChange={value => setJobConfig(value, 'config.process[0].model.layer_offloading')}
            docKey="model.layer_offloading"
          />
          {jobConfig.config.process[0].model.layer_offloading && (
            <div className="pt-2">
              <SliderInput
                label="Transformer Offload %"
                value={Math.round(
                  (jobConfig.config.process[0].model.layer_offloading_transformer_percent ?? 1) * 100,
                )}
                onChange={value =>
                  setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_transformer_percent')
                }
                min={0}
                max={100}
                step={1}
              />
              <SliderInput
                label="Text Encoder Offload %"
                value={Math.round(
                  (jobConfig.config.process[0].model.layer_offloading_text_encoder_percent ?? 1) * 100,
                )}
                onChange={value =>
                  setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_text_encoder_percent')
                }
                min={0}
                max={100}
                step={1}
              />
            </div>
          )}
        </>
      )}
    </Card>
  );
}
