import { Checkbox, FormGroup, NumberInput, SelectInput, TextInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';
import DataComponentSelector from './DataComponentSelector';
import { CustomComponentFields, isCustomComponent, useCustomComponents } from './CustomComponentOptions';

type Props = {
  process: JobConfig['config']['process'][number];
  setJobConfig: (value: unknown, key: string) => void;
  isMoss: boolean;
  officialMossEdit: boolean;
};

export default function ObjectiveOptions({ process: mossProcess, setJobConfig, isMoss, officialMossEdit }: Props) {
  const custom=useCustomComponents('loss',mossProcess.train.loss_type);
  return (
    <>
      {isMoss && !officialMossEdit && <FormGroup label="Local conditioning and update hooks">
        <DataComponentSelector kind="conditioning" label="Conditioning transform" selected={mossProcess.train.conditioning_component}
          values={mossProcess.train.conditioning_component_params}
          setSelected={(name,params)=>{setJobConfig(params,'config.process[0].train.conditioning_component_params');setJobConfig(name,'config.process[0].train.conditioning_component');}}
          setField={(key,value)=>setJobConfig(value,`config.process[0].train.conditioning_component_params.${key}`)} />
        <DataComponentSelector kind="update" label="Update loss transform" selected={mossProcess.train.update_component}
          values={mossProcess.train.update_component_params}
          setSelected={(name,params)=>{setJobConfig(params,'config.process[0].train.update_component_params');setJobConfig(name,'config.process[0].train.update_component');}}
          setField={(key,value)=>setJobConfig(value,`config.process[0].train.update_component_params.${key}`)} />
      </FormGroup>}
      <SelectInput
        label="Loss Type"
        className="pt-2"
        value={mossProcess.train.loss_type}
        onChange={value => {
          if (value!==mossProcess.train.loss_type && (isCustomComponent(value)||isCustomComponent(mossProcess.train.loss_type))) {
            const selected=custom.components.find(c=>c.name===value);
            setJobConfig(selected ? {component_sha256:selected.sha256} : {},'config.process[0].train.loss_component_params');
          }
          setJobConfig(value, 'config.process[0].train.loss_type');
        }}
        options={[
          { value: 'mse', label: 'Mean Squared Error' },
          { value: 'mae', label: 'Mean Absolute Error' },
          { value: 'pseudo_huber', label: 'Pseudo-Huber' },
          { value: 'wavelet', label: 'Wavelet' },
          { value: 'band', label: 'Frequency Band' },
          { value: 'stepped', label: 'Stepped Recovery' },
          ...custom.options,
        ]}
      />
      <CustomComponentFields component={custom.component} selected={mossProcess.train.loss_type} errors={custom.errors} refresh={custom.refresh}
        values={mossProcess.train.loss_component_params ?? {}} onChange={(name,value) => setJobConfig(value,'config.process[0].train.loss_component_params.'+name)} />
      {isMoss && !officialMossEdit && mossProcess.network?.type !== 'full' && (
        <FormGroup label="Training guidance (CFG)" className="pt-2">
          <Checkbox label="Use classifier-free guidance during training"
            checked={mossProcess.train.do_cfg ?? false}
            onChange={value => setJobConfig(value, 'config.process[0].train.do_cfg')} />
          {mossProcess.train.do_cfg && <>
            <NumberInput label="Training guidance scale" min={0}
              value={mossProcess.train.cfg_scale ?? 1}
              onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.cfg_scale')} />
            <NumberInput label="Training guidance rescale (optional)" min={0}
              value={mossProcess.train.cfg_rescale ?? null}
              onChange={value => setJobConfig(value ?? undefined, 'config.process[0].train.cfg_rescale')} />
            <TextInput label="Training negative prompt or .txt path" placeholder="Literal text or a UTF-8 file path" value={mossProcess.train.negative_prompt ?? ''}
              onChange={value => setJobConfig(value, 'config.process[0].train.negative_prompt')} />
            <p className="text-xs text-gray-400">Use an unmasked Base adapter with the frozen encoder kept available. A negative-prompt file uses one nonblank prompt per line and requires batch and accumulation one. Fused Automagic3 is verified at 768px with batch and accumulation one, MSE and no auxiliary objectives.</p>
          </>}
        </FormGroup>
      )}
      {isMoss && !officialMossEdit && (
        <FormGroup label="Timestep-zero objective" className="pt-2">
          {mossProcess.network?.type !== 'full' && <>
            <SelectInput label="Perceptual loss"
              value={mossProcess.train.diffusion_feature_extractor_path === 'v5' ? 'v4' : (mossProcess.train.diffusion_feature_extractor_path ?? 'off')}
              options={[ {value:'off',label:'Off'}, {value:'v3',label:'Fixed SigLIP2 + VGG (v3)'}, {value:'v4',label:'SigLIP2 NaFlex (v4 / stock v5)'}, {value:'v5_recovery',label:'SigLIP2 NaFlex (v5 intended recovery)'}, {value:'v6',label:'DINOv3 ViT-H+ (v6)'}, {value:'v7',label:'TIPSv2 depth, normals and segmentation (v7)'}, {value:'v8',label:'TIPSv2 partial denoise (v8)'}, {value:'v9',label:'Sapiens2 1B (v9)'}, {value:'v10',label:'VGG features (v10)'}]}
              onChange={value => setJobConfig(value === 'off' ? null : value, 'config.process[0].train.diffusion_feature_extractor_path')} />
            {['v3','v4','v5','v5_recovery','v6','v7','v8','v9','v10'].includes(mossProcess.train.diffusion_feature_extractor_path ?? '') && <>
              {mossProcess.train.diffusion_feature_extractor_path === 'v3' && (
                <TextInput label="Local fixed-512 SigLIP2 vision-only model.safetensors (with adjacent config and processor config)"
                  value={mossProcess.train.moss_siglip_fixed_features_path ?? ''}
                  onChange={value => setJobConfig(value, 'config.process[0].train.moss_siglip_fixed_features_path')} />
              )}
              {['v4','v5','v5_recovery'].includes(mossProcess.train.diffusion_feature_extractor_path ?? '') ? (
                <TextInput label="Local NaFlex vision-only model.safetensors (with adjacent config and processor config)"
                  value={mossProcess.train.moss_siglip_features_path ?? ''}
                  onChange={value => setJobConfig(value, 'config.process[0].train.moss_siglip_features_path')} />
              ) : mossProcess.train.diffusion_feature_extractor_path === 'v6' ? (
                <TextInput label="Local Meta DINOv3 ViT-H+ model.safetensors (with adjacent config and processor config)"
                  value={mossProcess.train.moss_dinov3_features_path ?? ''}
                  onChange={value => setJobConfig(value, 'config.process[0].train.moss_dinov3_features_path')} />
              ) : mossProcess.train.diffusion_feature_extractor_path === 'v9' ? (
                <TextInput label="Local Meta Sapiens2 1B model.safetensors (with adjacent config and processor config)"
                  value={mossProcess.train.moss_sapiens2_features_path ?? ''}
                  onChange={value => setJobConfig(value, 'config.process[0].train.moss_sapiens2_features_path')} />
              ) : ['v7','v8'].includes(mossProcess.train.diffusion_feature_extractor_path ?? '') ? (
                <TextInput label="Local Google TIPSv2 B14 DPT weights (.safetensors)"
                  value={mossProcess.train.moss_tipsv2_features_path ?? ''}
                  onChange={value => setJobConfig(value, 'config.process[0].train.moss_tipsv2_features_path')} />
              ) : (
                <TextInput label="Local VGG16 ImageNet feature weights (.safetensors)"
                  value={mossProcess.train.moss_vgg16_features_path ?? ''}
                  onChange={value => setJobConfig(value, 'config.process[0].train.moss_vgg16_features_path')} />
              )}
              <NumberInput label="Perceptual loss weight" min={0.000001}
                value={mossProcess.train.diffusion_feature_extractor_weight ?? 1}
                onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.diffusion_feature_extractor_weight')} />
              <p className="text-xs text-gray-400">Use unmasked 256px Base LoRA with AdamW, no disk latent cache or previews, and batch and accumulation one. v3 compares fixed-512 SigLIP2 and VGG16 features; v4 and stock v5 compare fully denoised NaFlex features; intended v5 uses 50-slot recovery on the standard linear grid. v6 uses DINOv3 patch and CLS features; v7 and v8 use TIPSv2; v9 uses Sapiens2 with inverse-sigma-squared weighting; v10 uses VGG.</p>
            </>}
            <Checkbox label="Fourier magnitude loss"
              checked={mossProcess.train.do_fft_loss ?? false}
              onChange={value => {
                setJobConfig(value, 'config.process[0].train.do_fft_loss');
                if (!value) setJobConfig(false, 'config.process[0].train.do_fft_velocity_equiv_weight');
              }} />
            {mossProcess.train.do_fft_loss && <Checkbox label="Velocity-equivalent Fourier weighting"
              checked={mossProcess.train.do_fft_velocity_equiv_weight ?? false}
              onChange={value => setJobConfig(value, 'config.process[0].train.do_fft_velocity_equiv_weight')} />}
            <Checkbox label="Target prediction standard deviation"
              docKey="moss.target_prediction_std"
              checked={mossProcess.train.target_norm_std ?? false}
              onChange={value => setJobConfig(value, 'config.process[0].train.target_norm_std')} />
            {mossProcess.train.target_norm_std && <NumberInput label="Target standard deviation" min={0.000001}
              value={mossProcess.train.target_norm_std_value ?? 1}
              onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.target_norm_std_value')} />}
          </>}
          <Checkbox label="Train against the clean latent"
            disabled={!mossProcess.train.t0_loss_target && (!['mse', 'mae', 'pseudo_huber'].includes(mossProcess.train.loss_type ?? 'mse') || mossProcess.train.timestep_type !== 'linear')}
            checked={mossProcess.train.t0_loss_target ?? false}
            onChange={value => {
              setJobConfig(value, 'config.process[0].train.t0_loss_target');
              if (!value) setJobConfig(false, 'config.process[0].train.t0_velocity_equiv_weight');
            }} />
          {mossProcess.train.t0_loss_target && <Checkbox label="Use velocity-equivalent weighting"
            checked={mossProcess.train.t0_velocity_equiv_weight ?? false}
            onChange={value => setJobConfig(value, 'config.process[0].train.t0_velocity_equiv_weight')} />}
          <p className="text-xs text-gray-400">Use unmasked Base training with Linear and no auxiliary objectives. MAE and pseudo-Huber require batch and accumulation one, fixed shift and compilation off.</p>
        </FormGroup>
      )}
    </>
  );
}
