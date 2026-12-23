import { Checkbox, FormGroup, NumberInput, TextInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  process: JobConfig['config']['process'][number];
  setJobConfig: (value: unknown, key: string) => void;
  disableSections: string[];
  isMoss: boolean;
  officialMossEdit: boolean;
  isVideoModel: boolean;
};

export default function PreservationOptions({ process, setJobConfig, disableSections, isMoss, officialMossEdit, isVideoModel }: Props) {
  const { train } = process;
  return (
    <>
      {disableSections.includes('train.diff_output_preservation') ||
      disableSections.includes('train.blank_prompt_preservation') ? null : (
        <FormGroup label="Regularization">
          <></>
        </FormGroup>
      )}
      {disableSections.includes('train.diff_output_preservation') ? null : (
        <>
          <Checkbox
            label="Differential Output Preservation"
            docKey={'config.process[0].train.diff_output_preservation'}
            className="pt-1"
            checked={train.diff_output_preservation || false}
            onChange={value => {
              setJobConfig(value, 'config.process[0].train.diff_output_preservation');
              if (value && process.model.arch?.split(':')[0] !== 'moss_image' &&
                  train.blank_prompt_preservation) {
                setJobConfig(false, 'config.process[0].train.blank_prompt_preservation');
              }
            }}
          />
          {train.diff_output_preservation && (
            <>
              {process.model.arch?.split(':')[0] === 'moss_image' &&
                train.optimizer_params?.fused === true && (
                <p className="pt-1 text-sm text-amber-300">
                  Fused Automagic3 can use differential preservation on its own with ordinary BF16 MSE training. It cannot stack it with blank preservation or other objectives.
                </p>
              )}
              <NumberInput
                label="DOP Loss Multiplier"
                className="pt-2"
                value={train.diff_output_preservation_multiplier as number}
                onChange={value =>
                  setJobConfig(value, 'config.process[0].train.diff_output_preservation_multiplier')
                }
                placeholder="eg. 1.0"
                min={0}
              />
              <TextInput
                label="DOP Preservation Class"
                className="pt-2 pb-4"
                value={train.diff_output_preservation_class as string}
                onChange={value =>
                  setJobConfig(value, 'config.process[0].train.diff_output_preservation_class')
                }
                placeholder="eg. woman"
              />
            </>
          )}
        </>
      )}
      {!isVideoModel && <>
        <Checkbox label="Preserve Outside Dataset Masks" className="pt-1"
          docKey="train.inverted_mask_prior"
          checked={train.inverted_mask_prior ?? false}
          onChange={value => setJobConfig(value, 'config.process[0].train.inverted_mask_prior')} />
        {train.inverted_mask_prior && <NumberInput
          label="Outside Mask Loss Multiplier" min={0.000001}
          value={train.inverted_mask_prior_multiplier ?? 0.5}
          onChange={value => setJobConfig(value, 'config.process[0].train.inverted_mask_prior_multiplier')} />}
      </>}
      {disableSections.includes('train.blank_prompt_preservation') ? null : (
        <>
          <Checkbox
            label="Blank Prompt Preservation"
            docKey={'config.process[0].train.blank_prompt_preservation'}
            className="pt-1"
            checked={train.blank_prompt_preservation || false}
            onChange={value => {
              setJobConfig(value, 'config.process[0].train.blank_prompt_preservation');
              if (value && process.model.arch?.split(':')[0] !== 'moss_image' &&
                  train.diff_output_preservation) {
                setJobConfig(false, 'config.process[0].train.diff_output_preservation');
              }
            }}
          />
          {train.blank_prompt_preservation && (
            <>
              {isMoss && !officialMossEdit && train.optimizer_params.fused && (
                <p className="text-xs text-gray-400">Fused Automagic3 supports one 768px Base LoRA dataset with image alpha or external mask files, Linear MSE, BF16, batch and accumulation one, zero loader workers, and no other objective. The mask applies to the training loss; blank-prompt preservation still covers the whole image.</p>
              )}
              <NumberInput
                label="BPP Loss Multiplier"
                className="pt-2"
                value={
                  (train.blank_prompt_preservation_multiplier as number) || 1.0
                }
                onChange={value =>
                  setJobConfig(value, 'config.process[0].train.blank_prompt_preservation_multiplier')
                }
                placeholder="eg. 1.0"
                min={0}
              />
            </>
          )}
        </>
      )}
    </>
  );
}
