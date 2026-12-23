import { Checkbox, FormGroup, NumberInput, SelectInput, TextInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  process: JobConfig['config']['process'][number];
  setJobConfig: (value: unknown, key: string) => void;
  isMoss: boolean;
  officialMossEdit: boolean;
  disableSections: string[];
};

export default function EncoderOptions({ process: mossProcess, setJobConfig, isMoss, officialMossEdit, disableSections }: Props) {
  const sameFolderUnload = mossProcess.datasets.some(dataset => dataset.control_from_same_folder);
  const sameFolderMasked = Boolean(mossProcess.kohaku_options?.MASKED_TRAINING)
    || mossProcess.datasets.some(dataset => dataset.alpha_mask || dataset.mask_path || dataset.kohaku_qwen_mask_cache);
  const boundedSameFolderUnload = mossProcess.datasets.length === 1 && mossProcess.train.batch_size === 1
    && (mossProcess.train.gradient_accumulation ?? 1) === 1 && mossProcess.train.steps >= 1
    && mossProcess.train.steps <= (sameFolderMasked ? 128 : 1024);
  const releaseWithPeriodicPreviews = !sameFolderMasked
    && mossProcess.train.skip_first_sample && (!sameFolderUnload || !mossProcess.first_sample)
    && (mossProcess.sample?.samples?.length ?? 0) >= 1
    && (mossProcess.sample?.samples?.length ?? 0) + (mossProcess.first_sample?.samples?.length ?? 0) <= 8;
  const officialUnloadReady = mossProcess.train.cache_text_embeddings
    && (mossProcess.train.disable_sampling || releaseWithPeriodicPreviews)
    && !mossProcess.train.train_text_encoder && (mossProcess.kohaku_options?.NUM_WORKERS ?? 0) === 0
    && mossProcess.datasets.every(dataset => !dataset.caption_dropout_rate)
    && (!sameFolderUnload || boundedSameFolderUnload);


  return (
    <>
      <FormGroup label="Text Encoder Optimizations" className="pt-2">
        {(officialMossEdit || !disableSections.includes('train.unload_text_encoder')) && (
          <>
            <Checkbox
              label={officialMossEdit ? 'Release vision and text encoders after caching' : 'Unload TE'}
              checked={mossProcess.train.unload_text_encoder || false}
              disabled={officialMossEdit && (!officialUnloadReady
                || (mossProcess.network?.type === 'full' && (mossProcess.model.arch !== 'moss_image:base_edit'
                  || mossProcess.datasets.length !== 1
                  || mossProcess.datasets[0]?.resolution?.length !== 1
                  || mossProcess.datasets[0]?.resolution?.[0] !== 768
                  || !mossProcess.train.disable_sampling))) && !mossProcess.train.unload_text_encoder}
              docKey={'train.unload_text_encoder'}
              onChange={value => {
                setJobConfig(value, 'config.process[0].train.unload_text_encoder');
                if (value && !isMoss) {
                  setJobConfig(false, 'config.process[0].train.cache_text_embeddings');
                }
              }}
            />
            {officialMossEdit && <p className="text-xs text-gray-400">
              {mossProcess.network?.type === "full" && "Full Model release is verified at 768px with two fixed reference folders and previews off. "}Cache text embeddings and use fixed captions with zero loader workers. Unmasked jobs can keep up to eight preview rows with explicit references if Skip First Sample is on. For fixed-reference training, those rows can include a separate startup preset. For other jobs, disable previews. Same-folder release requires one dataset, batch and accumulation one, and no extra objectives. The limit is 1,024 planned steps without masks or 128 with masks. It stops before training if the job needs more than 128 distinct caption/reference combinations.
            </p>}
          </>
        )}
        <Checkbox
          label="Cache Text Embeddings"
          checked={mossProcess.train.cache_text_embeddings || false}
          docKey={isMoss ? "moss.cache_text_embeddings" : "train.cache_text_embeddings"}
          onChange={value => {
            setJobConfig(value, 'config.process[0].train.cache_text_embeddings');
            if (value && !isMoss) {
              setJobConfig(false, 'config.process[0].train.unload_text_encoder');
            }
            if (!value && officialMossEdit && mossProcess.train.unload_text_encoder) {
              setJobConfig(false, 'config.process[0].train.unload_text_encoder');
            }
          }}
        />
      </FormGroup>
    </>
  );
}
