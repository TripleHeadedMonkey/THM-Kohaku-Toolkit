import { useMemo } from 'react';
import Card from '@/components/Card';
import tested from '../../../../../backend/signed_subject_preset.json';
import { SelectInput } from '@/components/formInputs';
import { Checkbox } from '@/components/formInputs';
import { FormGroup } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import KohakuOptions from './KohakuOptions';
import ScheduledUpdateOptions from './ScheduledUpdateOptions';
import LearningRateScheduleOptions from './LearningRateScheduleOptions';
import PreservationOptions from './PreservationOptions';
import OptimizerOptions from './OptimizerOptions';
import TimestepOptions from './TimestepOptions';
import ObjectiveOptions from './ObjectiveOptions';
import EncoderOptions from './EncoderOptions';
import ResumeLearningRateField from './ResumeLearningRateField';
import ResumeTrainingControls from './ResumeTrainingControls';
import HeldOutValidationForm from './HeldOutValidationForm';
import { OptimizerTuningOptions } from './OptimizerOptions';
import type { JobConfig } from '@/types';
import type { ModelArch } from './options';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  runId: string | null;
  modelArch: ModelArch;
  disableSections: string[];
  isVideoModel: boolean;
  officialMossEdit: boolean;
  isMoss: boolean;
  mossProcess: JobConfig['config']['process'][number];
};

export default function TrainingJobCard({ jobConfig, setJobConfig, runId, modelArch, disableSections, isVideoModel, officialMossEdit, isMoss, mossProcess }: Props) {
  const optim = jobConfig.config.process[0].train.optimizer_params;
  const numTrainingCols = useMemo(() => {
    let count = 4;
    if (!disableSections.includes('train.diff_output_preservation')) {
      count += 1;
    }
    return count;
  }, [disableSections]);

  let trainingBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';

  if (numTrainingCols == 5) {
    trainingBarClass = 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6';
  }


  return (
    <Card title="Training">
      <KohakuOptions group="training" jobConfig={jobConfig} setJobConfig={setJobConfig} />
      {isMoss && !officialMossEdit && mossProcess.kohaku_options?.EDIT_TRAINING !== true &&
        <ScheduledUpdateOptions process={mossProcess} set={setJobConfig} />}
      {mossProcess.model.arch === 'moss_image:base' && mossProcess.train.optimizer === 'automagic3' &&
        <button type="button" className="mb-3 mr-2 rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
          onClick={() => setJobConfig({ ...optim, ...tested.automagic3 }, 'config.process[0].train.optimizer_params')}>
          Apply tested non-fused Automagic3 settings
        </button>}
      {mossProcess.model.arch === 'moss_image:base' && (
        mossProcess.network?.type === 'loha' || mossProcess.network?.type === 'lora'
      ) && <button type="button" className="mb-3 rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
        onClick={() => setJobConfig(
          mossProcess.network?.type === 'loha' ? tested.adapter.loha.starting_lr : tested.adapter.lora.starting_lr,
          'config.process[0].train.lr',
        )}>
        Apply tested {mossProcess.network?.type === 'loha' ? 'LoHa' : 'LoRA'} starting learning rate
      </button>}
       <LearningRateScheduleOptions train={mossProcess.train} setJobConfig={setJobConfig} />
      {!isVideoModel && <HeldOutValidationForm
        config={jobConfig.config.process[0].train.validation_config}
        onCommit={value => setJobConfig(value, 'config.process[0].train.validation_config')} />}
      <div className={trainingBarClass}>
        <div>
          <NumberInput
            label="Batch Size"
            value={jobConfig.config.process[0].train.batch_size}
            onChange={value => setJobConfig(value, 'config.process[0].train.batch_size')}
            placeholder="eg. 4"
            min={1}
            required
          />
          <NumberInput
            label="Gradient Accumulation"
            className="pt-2"
            value={jobConfig.config.process[0].train.gradient_accumulation}
            onChange={value => setJobConfig(value, 'config.process[0].train.gradient_accumulation')}
            placeholder="eg. 1"
            min={1}
            required
          />
          <NumberInput
            label="Steps"
            className="pt-2"
            value={jobConfig.config.process[0].train.steps}
            onChange={value => setJobConfig(value, 'config.process[0].train.steps')}
            placeholder="eg. 2000"
            min={1}
            required
          />
        </div>
        <div>
          <OptimizerOptions process={mossProcess} setJobConfig={setJobConfig} isMoss={isMoss} officialMossEdit={officialMossEdit} />
          {jobConfig.config.process[0].train.train_text_encoder &&
            <div className="mt-2">
              {jobConfig.config.process[0].train.train_unet &&
                <NumberInput label="Transformer LR override" min={0}
                  value={jobConfig.config.process[0].train.unet_lr ?? null}
                  placeholder="Inherit learning rate"
                  onChange={value => setJobConfig(value ?? undefined,'config.process[0].train.unet_lr')} />}
              <NumberInput label="Text encoder LR override" min={0}
                value={jobConfig.config.process[0].train.text_encoder_lr ?? null}
                placeholder="Inherit learning rate"
                onChange={value => setJobConfig(value ?? undefined,'config.process[0].train.text_encoder_lr')} />
            </div>}
          <ResumeLearningRateField editing={Boolean(runId)} jobConfig={jobConfig} setJobConfig={setJobConfig} />
          {runId && <ResumeTrainingControls job={jobConfig} update={setJobConfig} />}
          {jobConfig.config.process[0].datasets.some(dataset => dataset.is_reg) && (
            <>
            <SelectInput label="Regularization batch schedule" docKey="train.reg_batch_schedule"
              value={jobConfig.config.process[0].train.reg_batch_schedule ?? 'mixed'}
              options={[{value:'mixed', label:'Mixed sampling'}, {value:'alternating', label:'AI Toolkit alternating batches'}]}
              onChange={value => setJobConfig(value, 'config.process[0].train.reg_batch_schedule')} />
            <NumberInput
              label="Regularization Weight"
              className="pt-2"
              value={jobConfig.config.process[0].train.reg_weight ?? 1}
              min={0}
              docKey="train.reg_weight"
              onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.reg_weight')}
            />
            </>
          )}
          <OptimizerTuningOptions process={mossProcess} setJobConfig={setJobConfig} />
        </div>
        <div>
          <TimestepOptions process={mossProcess} setJobConfig={setJobConfig} disableSections={disableSections}
            isMoss={isMoss} officialMossEdit={officialMossEdit} />
          {modelArch?.additionalSections?.includes('train.audio_loss_multiplier') && (
            <NumberInput
              label="Audio Loss Multiplier"
              className="pt-2"
              value={mossProcess.train.audio_loss_multiplier as number}
              onChange={value => setJobConfig(value, 'config.process[0].train.audio_loss_multiplier')}
              placeholder="eg. 1.0"
              docKey={'train.audio_loss_multiplier'}
              min={0}
            />
          )}
          <ObjectiveOptions process={mossProcess} setJobConfig={setJobConfig} isMoss={isMoss} officialMossEdit={officialMossEdit} />
        </div>
        <div>
          <FormGroup label="EMA (Exponential Moving Average)">
            <Checkbox
              label="Use EMA"
              className="pt-1"
              checked={jobConfig.config.process[0].train.ema_config?.use_ema || false}
              onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.use_ema')}
            />
          </FormGroup>
          {jobConfig.config.process[0].train.ema_config?.use_ema && (
            <NumberInput
              label="EMA Decay"
              className="pt-2"
              value={jobConfig.config.process[0].train.ema_config?.ema_decay ?? 0.999}
              onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.ema_decay')}
              placeholder="eg. 0.99"
              min={0}
            />
          )}

          <EncoderOptions process={mossProcess} setJobConfig={setJobConfig} isMoss={isMoss} officialMossEdit={officialMossEdit} disableSections={disableSections} />
        </div>
        <div>
          <PreservationOptions process={mossProcess} setJobConfig={setJobConfig}
            disableSections={disableSections} isMoss={isMoss} officialMossEdit={officialMossEdit} isVideoModel={isVideoModel} />
        </div>
      </div>
    </Card>
  );
}
