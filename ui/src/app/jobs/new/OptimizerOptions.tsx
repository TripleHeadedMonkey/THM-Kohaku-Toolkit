import { Checkbox, FormGroup, NumberInput, SelectInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';
import { CustomComponentFields, isCustomComponent, useCustomComponents } from './CustomComponentOptions';

type Props = {
  process: JobConfig['config']['process'][number];
  setJobConfig: (value: unknown, key: string) => void;
};

export default function OptimizerOptions({ process: mossProcess, setJobConfig, isMoss, officialMossEdit }: Props & {
  isMoss: boolean;
  officialMossEdit: boolean;
}) {
  const optim = mossProcess.train.optimizer_params;
  const custom = useCustomComponents("optimizer", mossProcess.train.optimizer);
  return (
    <>
      <SelectInput
        label="Optimizer"
        value={mossProcess.train.optimizer}
        onChange={value => {
          const train = mossProcess.train;
          if (isCustomComponent(value) || isCustomComponent(train.optimizer)) {
            if (value === train.optimizer) return;
            const { weight_decay, eps, betas } = optim;
            setJobConfig({ ...train, optimizer: value, optimizer_params: {
              ...(weight_decay !== undefined ? { weight_decay } : {}),
              ...(eps !== undefined ? { eps } : {}),
              ...(value !== 'automagic3' && betas ? { betas } : {}),
              ...(value === 'adamconvrot' ? { qtype: 'convrot8' } : {}),
              ...(value === 'automagicexperiment' ? { fused: false, polarity_history: 4, betas: [0, 0.999] } : {}),
              ...(custom.components.find(c => c.name === value) ? { component_sha256: custom.components.find(c => c.name === value)?.sha256 } : {}),
            } }, 'config.process[0].train');
            return;
          }
          const scopedAdaptives = ['automagic', 'automagic2', 'automagicexperiment'];
          if (value === train.optimizer && (value === 'adamconvrot' || scopedAdaptives.includes(value))) return;
          if (scopedAdaptives.includes(value) || scopedAdaptives.includes(train.optimizer)) {
            setJobConfig({ ...train, optimizer: value, optimizer_params: {
              ...(optim.weight_decay !== undefined ? { weight_decay: optim.weight_decay } : {}),
              ...(value === 'adamconvrot' ? { qtype: 'convrot8' } : {}),
              ...(value === 'automagicexperiment' ? { fused: false, polarity_history: 4, betas: [0, 0.999] } : {}),
            } }, 'config.process[0].train');
            return;
          }
          if (value === 'adamconvrot' || train.optimizer === 'adamconvrot') {
            const { weight_decay, eps, betas } = optim;
            setJobConfig({ ...train, optimizer: value, optimizer_params: {
              ...(weight_decay !== undefined ? { weight_decay } : {}),
              ...(eps !== undefined ? { eps } : {}),
              ...(value !== 'automagic3' && betas ? { betas } : {}),
              ...(value === 'adamconvrot' ? { qtype: 'convrot8' } : {}),
            } }, 'config.process[0].train');
            return;
          }
          if (mossProcess.train.optimizer === 'prodigy' && value !== 'prodigy') {
            setJobConfig({weight_decay:optim.weight_decay,
              ...(optim.eps !== undefined ? {eps:optim.eps} : {}),
              ...(value !== 'automagic3' && optim.betas ? {betas:optim.betas} : {})},
              'config.process[0].train.optimizer_params');
          }
          setJobConfig(value, 'config.process[0].train.optimizer');
        }}
        options={[
          { value: 'adam', label: 'Adam' },
          { value: 'adam8bit', label: 'Adam 8-bit' },
          { value: 'adamw8bit', label: 'AdamW8Bit' },
          { value: 'adagrad', label: 'Adagrad' },
          { value: 'adafactor', label: 'Adafactor (external schedule)' },
          { value: 'lion', label: 'Lion' },
          { value: 'lion8bit', label: 'Lion 8-bit' },
          { value: 'ademamix8bit', label: 'AdEMAMix 8-bit' },
          ...(isMoss && !officialMossEdit && mossProcess.network?.type !== 'full' ? [
            { value: 'dadaptationadam', label: 'D-Adaptation Adam (Base LoRA)' },
            { value: 'dadaptationlion', label: 'D-Adaptation Lion (Base LoRA)' },
            { value: 'prodigy8bit', label: 'Prodigy 8-bit state (Base LoRA)' },
            { value: 'automagic', label: 'Legacy Automagic (Base LoRA)' },
            { value: 'automagicexperiment', label: 'Experimental Automagic (Base LoRA)' },
            { value: 'automagic2', label: 'Automagic2 (Base LoRA, fused)' },
            { value: 'automagic4', label: 'Automagic4 (Base LoRA, non-fused)' },
            { value: 'adamconvrot', label: 'AdamConvRot (Base LoRA)' },
          ] : []),
          { value: 'adamw', label: 'AdamW' },
          { value: 'prodigy', label: 'Prodigy' },
          { value: 'automagic3', label: 'Automagic3' },
          ...custom.options,
        ]}
      />
      <CustomComponentFields component={custom.component} selected={mossProcess.train.optimizer} errors={custom.errors} refresh={custom.refresh}
        values={optim as Record<string, unknown>} onChange={(name,value) => setJobConfig(value, "config.process[0].train.optimizer_params."+name)} />
      <NumberInput
        label="Learning Rate"
        className="pt-2"
        value={mossProcess.train.lr}
        onChange={value => setJobConfig(value, 'config.process[0].train.lr')}
        placeholder="eg. 0.0001"
        min={0}
        required
      />
      {isMoss && mossProcess.train.optimizer === 'adamconvrot' && (
        <>
          <SelectInput label="AdamConvRot state width"
            value={optim.qtype === 'convrotint8' ? 'convrot8' : (optim.qtype ?? 'convrot8')}
            options={[{ value: 'convrot8', label: '8-bit (stock default)' }, ...[7, 6, 5, 4, 3, 2].map(bits => ({ value: `convrotint${bits}`, label: `${bits}-bit` }))]}
            onChange={value => setJobConfig({ ...optim, qtype: value }, 'config.process[0].train.optimizer_params')} />
          <Checkbox label="AdamConvRot update during backward" checked={optim.fused === true}
            onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.fused')} />
          <p className="text-xs text-gray-400">Compresses optimizer moments, not model weights. Keep the original width and update mode when resuming. Verified for 256px unmasked Base LoRA, BF16, batch and accumulation one, constant learning rate and previews off. Updating during backward requires clipping and EMA off.</p>
        </>
      )}
      {isMoss && mossProcess.train.optimizer === 'automagic' && (
        <p className="text-xs text-gray-400">Keeps an 8-bit adaptive rate per weight. Verified for non-fused 256px unmasked Base LoRA, BF16, batch and accumulation one, constant schedule and previews off. The tested initial rate is 0.00002. Keep that setting unchanged when resuming.</p>
      )}
      {isMoss && mossProcess.train.optimizer === 'automagicexperiment' && (
        <>
          <Checkbox label="Experimental Automagic update during backward" checked={optim.fused === true}
            onChange={value => setJobConfig({ ...optim, fused: value, polarity_history: value ? 8 : 4 }, 'config.process[0].train.optimizer_params')} />
          <p className="text-xs text-gray-400">Uses 8-bit optimizer moments, not 8-bit model weights. Use 256px unmasked Base BF16 LoRA, batch and accumulation one, a constant schedule and previews off. Updates during backward use eight sign slots and require clipping off. Keep the mode unchanged when resuming.</p>
        </>
      )}
      {isMoss && mossProcess.train.optimizer === 'automagic2' && (
        <p className="text-xs text-gray-400">Adapts the rate separately for each tensor. Use 256px unmasked Base LoRA, BF16, batch and accumulation one, clipping and previews off, and a constant schedule. The tested starting rate is 0.00002. Keep the optimizer and initial rate unchanged when resuming.</p>
      )}
      {isMoss && mossProcess.train.optimizer === 'automagic4' && (
        <p className="text-xs text-gray-400">Measures parameter sensitivity in the first step, then adjusts its own learning rate. Use 256px unmasked Base LoRA with BF16, batch and accumulation one, a constant external scheduler and previews off.</p>
      )}
      {isMoss && mossProcess.train.optimizer === 'prodigy8bit' && (
        <p className="text-xs text-gray-400">Stores optimizer history in 8-bit between updates and in checkpoints. This reduces saved state, not necessarily peak memory. Use 256px Base LoRA with BF16, batch and accumulation one, constant learning rate and previews off.</p>
      )}
      {isMoss && mossProcess.train.optimizer === 'prodigy' && (
        <p className="text-xs text-gray-400">1.0 is a starting point, not a minimum. Your explicit rate is kept.</p>
      )}
    </>
  );
}

export function OptimizerTuningOptions({ process: mossProcess, setJobConfig }: Props) {
  const optim = mossProcess.train.optimizer_params;
  return (
    <>
      <NumberInput
        label="Weight Decay"
        className="pt-2"
        value={mossProcess.train.optimizer_params.weight_decay}
        onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.weight_decay')}
        placeholder="eg. 0.0001"
        min={0}
        required
      />
      {mossProcess.train.optimizer === 'prodigy' && (
        <FormGroup label="Prodigy tuning">
          <NumberInput label="D coefficient" min={0.000001} value={optim.d_coef ?? 1}
            onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.optimizer_params.d_coef')} />
          <NumberInput label="Initial D estimate" min={0.000000000001} value={optim.d0 ?? 0.000001}
            onChange={value => setJobConfig(value ?? 0.000001, 'config.process[0].train.optimizer_params.d0')} />
          <NumberInput label="Statistics stride" min={1} value={optim.slice_p ?? 1}
            onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.optimizer_params.slice_p')} />
          <Checkbox label="Safeguard warmup" checked={optim.safeguard_warmup ?? false}
            onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.safeguard_warmup')} />
          <Checkbox label="Bias correction" checked={optim.use_bias_correction ?? false}
            onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.use_bias_correction')} />
        </FormGroup>
      )}
    </>
  );
}
