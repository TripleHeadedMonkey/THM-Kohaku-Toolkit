import { NumberInput, SelectInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';
import { CustomComponentFields, useCustomComponents } from './CustomComponentOptions';
import defaults from '../../../../../backend/aitk_schedule_defaults.json';

type Props = {
  train: JobConfig['config']['process'][number]['train'];
  setJobConfig: (value: unknown, key: string) => void;
};

export default function LearningRateScheduleOptions({ train, setJobConfig }: Props) {
  const lrParams = train.lr_scheduler_params;
  const custom = useCustomComponents("scheduler", train.lr_scheduler);
  const restartStepsField = lrParams?.total_iters == null ? 'T_0' : 'total_iters';
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mb-4">
      <SelectInput label="Learning Rate Schedule" value={train.lr_scheduler ?? defaults.mode}
        onChange={value => {
          setJobConfig(value, 'config.process[0].train.lr_scheduler');
          const selected=custom.components.find(c => c.name===value);
          setJobConfig(value === 'step' ? {step_size:1} : selected ? {component_sha256:selected.sha256} : {}, 'config.process[0].train.lr_scheduler_params');
        }} options={[{value:'constant',label:'Constant'}, {value:'constant_with_warmup',label:'Constant with warmup'}, {value:'cosine',label:'Cosine'}, {value:'cosine_with_restarts',label:'Cosine with restarts'}, {value:'linear',label:'Linear'}, {value:'step',label:'Step'}, ...custom.options]} />
      <CustomComponentFields component={custom.component} selected={train.lr_scheduler} errors={custom.errors} refresh={custom.refresh}
        values={(lrParams ?? {}) as Record<string, unknown>} onChange={(name,value) => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.'+name)} />
      {train.lr_scheduler === 'constant' && <>
        <NumberInput label="Initial learning rate factor" min={0.000001} max={1} value={lrParams?.factor ?? defaults.constant_factor}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.factor')} />
        {Boolean(lrParams?.factor && lrParams.factor < 1) && <NumberInput label="Updates before full learning rate" min={1}
          value={lrParams?.total_iters ?? train.steps}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.total_iters')} />}
      </>}
      {train.lr_scheduler === 'constant_with_warmup' && <NumberInput
        label="Warmup Steps" min={0} value={train.lr_scheduler_params?.num_warmup_steps ?? defaults.warmup_steps}
        onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.num_warmup_steps')} />}
      {train.lr_scheduler === 'cosine_with_restarts' && <>
        <NumberInput label="First cosine cycle (updates)" min={1} value={lrParams?.[restartStepsField] ?? train.steps}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.' + restartStepsField)} />
        <NumberInput label="Cycle length multiplier" min={1} value={train.lr_scheduler_params?.T_mult ?? defaults.cosine_cycle_multiplier}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.T_mult')} />
        <NumberInput label="Minimum learning rate" min={0} value={train.lr_scheduler_params?.eta_min ?? defaults.cosine_min_lr}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.eta_min')} />
      </>}
      {train.lr_scheduler === 'linear' && <>
        <NumberInput label="Starting LR factor" min={0} value={train.lr_scheduler_params?.start_factor ?? defaults.linear_start_factor}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.start_factor')} />
        <NumberInput label="Ending LR factor" min={0} value={train.lr_scheduler_params?.end_factor ?? defaults.linear_end_factor}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.end_factor')} />
      </>}
      {train.lr_scheduler === 'step' && <>
        <NumberInput label="Steps between LR changes" min={1} value={train.lr_scheduler_params?.step_size ?? 1}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.step_size')} />
        <NumberInput label="LR multiplier" min={0} value={train.lr_scheduler_params?.gamma ?? defaults.step_gamma}
          onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.gamma')} />
      </>}
    </div>
  );
}
