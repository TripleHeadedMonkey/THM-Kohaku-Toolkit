import Card from '@/components/Card';
import tested from '../../../../../backend/signed_subject_preset.json';
import { TextInput } from '@/components/formInputs';
import { SelectInput } from '@/components/formInputs';
import { Checkbox } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import TargetNameField from './TargetNameField';
import DataComponentSelector from './DataComponentSelector';
import type { JobConfig } from '@/types';
import { CustomComponentFields, isCustomComponent, useCustomComponents } from './CustomComponentOptions';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  runId: string | null;
  disableSections: string[];
  isVideoModel: boolean;
  officialMossEdit: boolean;
  isMoss: boolean;
  mossProcess: JobConfig['config']['process'][number];
  intelProfile: boolean;
  arcFullExperimental: boolean;
  arcFullProbe: boolean;
};

export default function TargetJobCard({ jobConfig, setJobConfig, runId, disableSections, isVideoModel, officialMossEdit, isMoss, mossProcess, intelProfile, arcFullExperimental, arcFullProbe }: Props) {
  const local=useCustomComponents("adapter",mossProcess.network?.type);
  return (
    <Card title="Target">
      <SelectInput
        label="Target Type"
        value={jobConfig.config.process[0].network?.type ?? 'lora'}
        onChange={value => {
          const network = jobConfig.config.process[0].network;
          const selected=local.components.find(c=>c.name===value);
          const adapterParams=selected ? {component_sha256:selected.sha256} : undefined;
          const fullFields=value==='full' ? {} : {full_weight_component:undefined,full_weight_component_params:undefined,full_weight_targets:undefined,whole_hadamard_int8:undefined};
          const updated = value === 'lora' ? {...network, ...fullFields, type:value, adapter_component_params:adapterParams}
            : {...network, ...fullFields, type:value, adapter_component_params:adapterParams, dropout:undefined, pretrained_lora_path:undefined};
          if (value === 'full' && intelProfile) {
            const options = {...mossProcess.kohaku_options};
            delete options.LOW_VRAM_FULL;
            delete options.ALLOW_RESUME_ATTENTION_CHANGE;
            setJobConfig({
              ...mossProcess,
              model: {...mossProcess.model, quantize:false, layer_offloading:false},
              datasets: mossProcess.datasets,
              network: updated,
              kohaku_options: {...options, ARC_XPU_FULL:true, TRAIN_ATTENTION_BACKEND:'math'},
              train: {...mossProcess.train, batch_size:1, gradient_accumulation:1,
                dtype:'bf16', loss_type:'mse', optimizer:'adafactor', optimizer_params:{},
                timestep_type:'linear', lr:0.0001, max_grad_norm:0, do_cfg:false,
                train_unet:true, train_text_encoder:false, disable_sampling:true},
              save: {...mossProcess.save, save_format:'comfy', max_step_saves_to_keep:1},
            }, 'config.process[0]');
            return;
          }
          if (value !== 'full' && (mossProcess.kohaku_options?.ARC_XPU_FULL === true || mossProcess.kohaku_options?.ARC_XPU_FULL_PROBE === true || mossProcess.kohaku_options?.LOW_VRAM_FULL === true || mossProcess.kohaku_options?.TRAIN_ATTENTION_BACKEND || mossProcess.kohaku_options?.ALLOW_RESUME_ATTENTION_CHANGE)) {
            const options = {...mossProcess.kohaku_options};
            delete options.LOW_VRAM_FULL;
            delete options.TRAIN_ATTENTION_BACKEND;
            delete options.ARC_XPU_FULL_PROBE;
            delete options.ARC_XPU_FULL;
            delete options.ALLOW_RESUME_ATTENTION_CHANGE;
            setJobConfig({...mossProcess, network:updated, kohaku_options:options},
              'config.process[0]');
          } else {
            setJobConfig(updated, 'config.process[0].network');
          }
        }}
        options={[
          { value: 'lora', label: 'LoRA' },
              { value: 'loha', label: 'LoHa' },
          { value: 'lokr', label: 'LoKr' },
          ...(isMoss && !officialMossEdit && !intelProfile ? local.options : []),
          ...(intelProfile
            ? (isMoss && !officialMossEdit && (!runId || arcFullExperimental || arcFullProbe)
              ? [{ value: 'full', label: 'Full Model (Intel XPU, experimental)' }] : [])
            : (isMoss && mossProcess.model.arch !== 'moss_image:edit'
              ? [{ value: 'full', label: 'Full Model (BF16 Adafactor)' }] : [])),
        ]}
      />
      {isMoss && !officialMossEdit && !intelProfile && mossProcess.network?.type==='full' && <div className="space-y-2">
        <Checkbox label="Whole Transformer Hadamard INT8 (experimental)"
          checked={mossProcess.network.whole_hadamard_int8 ?? false}
          disabled={!!runId || !!mossProcess.network.full_weight_component}
          onChange={enabled => setJobConfig(enabled, 'config.process[0].network.whole_hadamard_int8')} />
        {mossProcess.network.whole_hadamard_int8 && <p className="text-xs text-gray-400">
          Every trainable transformer matrix gets full-size Hadamard factors. INT8 compresses
          the factors between updates; math stays FP32 and the final Comfy model is BF16.
          Select your learning rate independently. Turn this off before selecting a local
          selective method.
        </p>}
        {!mossProcess.network.whole_hadamard_int8 && <DataComponentSelector kind="full_weight" label="Local full-weight method" selected={mossProcess.network.full_weight_component}
          values={mossProcess.network.full_weight_component_params}
          setSelected={(name,params)=>setJobConfig({...mossProcess.network,full_weight_component:name,full_weight_component_params:params,full_weight_targets:name ? mossProcess.network?.full_weight_targets : undefined},'config.process[0].network')}
          setField={(key,value)=>setJobConfig(value,'config.process[0].network.full_weight_component_params.'+key)} />}
        {mossProcess.network.full_weight_component && <>
          <TargetNameField label="Exact dense linear module paths" values={mossProcess.network.full_weight_targets} onCommit={parts=>setJobConfig(parts,'config.process[0].network.full_weight_targets')} />
          <NumberInput label="Maximum trainable elements (including factors)" min={1} max={16000000}
            value={mossProcess.network.full_weight_max_elements ?? 1000000} onChange={value=>setJobConfig(value ?? 1000000,'config.process[0].network.full_weight_max_elements')} />
        </>}
      </div>}
      {isMoss && !officialMossEdit && !intelProfile && <CustomComponentFields component={local.component} selected={mossProcess.network?.type}
        errors={local.errors} values={mossProcess.network?.adapter_component_params ?? {}} refresh={local.refresh}
        onChange={(key,value)=>setJobConfig(value, 'config.process[0].network.adapter_component_params.'+key)} />}
      {(arcFullExperimental || arcFullProbe) && (
        <div className="space-y-2 text-xs text-gray-400">
          <p>Experimental Intel XPU Full Model: plain PyTorch with system-memory offloading.
            MOSS Base, local BF16 weights, and a local text encoder and VAE. The A380 was the test
            hardware, not a requirement. Resolutions, previews, saving and resume outside
            the smoke test are unverified on Intel.</p>
          {!runId && <Checkbox label="Use the verified 128px six-step smoke test (no previews, weights, or checkpoints)"
            checked={arcFullProbe} onChange={enabled => setJobConfig({
              ...mossProcess,
              datasets: enabled ? mossProcess.datasets.map(d => ({...d, resolution:[128]})) : mossProcess.datasets,
              kohaku_options: {...mossProcess.kohaku_options, ARC_XPU_FULL:true,
                ARC_XPU_FULL_PROBE:enabled, TRAIN_ATTENTION_BACKEND:'math'},
              train: enabled ? {...mossProcess.train, steps:6, disable_sampling:true} : mossProcess.train,
            }, 'config.process[0]')} />}
          {!arcFullProbe && <SelectInput label="Intel training attention"
            value={String(mossProcess.kohaku_options?.TRAIN_ATTENTION_BACKEND ?? 'math')}
            options={[{value:'math',label:'PyTorch Math'},{value:'auto',label:'PyTorch Auto (experimental)'}]}
            onChange={value => setJobConfig(value, 'config.process[0].kohaku_options.TRAIN_ATTENTION_BACKEND')} />}
          <a className="underline" href="https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/issues"
            target="_blank" rel="noreferrer">Report Intel Arc feedback on GitHub</a>
        </div>
      )}
      {mossProcess.network?.type === 'full' && !arcFullExperimental && !arcFullProbe && (
        <div className="space-y-2 text-xs text-gray-400">
          <p>Choose a local unquantized BF16 MOSS file. This trains and exports the backbone, not an adapter.
            Budget about 23 GiB of free output space. This profile keeps one checkpoint and uses no gradient clipping.</p>
          <div className="space-y-1">
            <label htmlFor="moss-train-attention" className="block text-gray-200">Training attention</label>
            <select id="moss-train-attention" aria-describedby="moss-train-attention-help"
              className="rounded bg-gray-800 p-2 text-gray-100"
              value={String(mossProcess.kohaku_options?.TRAIN_ATTENTION_BACKEND ?? 'preset')}
              onChange={e => setJobConfig(e.target.value, 'config.process[0].kohaku_options.TRAIN_ATTENTION_BACKEND')}>
              <option value="preset">Preset default</option>
              <option value="auto">PyTorch Auto</option>
              <option value="math">PyTorch Math (tiled reference)</option>
              <option value="efficient">PyTorch Efficient (CUDA)</option>
              <option value="efficient_strict">PyTorch Efficient, strict determinism (CUDA)</option>
              <option value="cudnn">PyTorch cuDNN (CUDA)</option>
            </select>
            {runId && <label className="block text-gray-200">
              <input type="checkbox" className="mr-2"
                checked={mossProcess.kohaku_options?.ALLOW_RESUME_ATTENTION_CHANGE === true}
                onChange={e => setJobConfig(e.target.checked,
                  'config.process[0].kohaku_options.ALLOW_RESUME_ATTENTION_CHANGE')} />
              Allow a different attention backend when resuming
            </label>}
            <p id="moss-train-attention-help" title="Lock an attention backend for repeatable testing. A lock alone does not guarantee bitwise results. Benchmarks depend on GPU, PyTorch build and input size.">
              Preset default keeps the existing regular routing and low-VRAM Math. Auto lets PyTorch choose.
              Lock a backend for controlled comparisons. An explicit resume switch keeps the saved optimizer but can change results. Math and strict Efficient repeated in
              our tested setups; a lock alone is not a guarantee. Benchmark the working choices on your GPU and PyTorch
              build for step time, peak memory and restart repeatability. CUDA-only choices are not Intel XPU claims.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
          {[false, true].map(lowVram => (
          <button key={String(lowVram)} type="button"
            aria-pressed={(mossProcess.kohaku_options?.LOW_VRAM_FULL === true) === lowVram}
            className="rounded bg-gray-800 px-2 py-1 text-gray-100 hover:bg-gray-700"
            onClick={() => setJobConfig({
              ...mossProcess,
              model: { ...mossProcess.model, quantize: false, layer_offloading: false },
              datasets: mossProcess.datasets.map(d => ({ ...d, resolution: [lowVram ? 512 : 256] })),
              kohaku_options: { ...mossProcess.kohaku_options, LOW_VRAM_FULL: lowVram },
              train: { ...mossProcess.train, batch_size: 1, gradient_accumulation: 1, dtype: 'bf16',
                loss_type: 'mse', do_cfg: false, diffusion_feature_extractor_path: null, target_norm_std: false, do_fft_loss: false, do_fft_velocity_equiv_weight: false, t0_loss_target: false, t0_velocity_equiv_weight: false,
                optimizer: 'adafactor', optimizer_params: {}, lr: 0.0001, timestep_type: 'linear', max_grad_norm: 0,
                cache_text_embeddings: !lowVram, disable_sampling: true, train_unet: true, train_text_encoder: false },
              save: { ...mossProcess.save, save_format: 'comfy', max_step_saves_to_keep: 1 },
            }, 'config.process[0]')}>
            {lowVram ? 'Apply 512px Low-VRAM settings' : 'Apply tested Full Model settings'}
          </button>
          ))}
          </div>
          {mossProcess.kohaku_options?.LOW_VRAM_FULL === true &&
            <p>Low-VRAM Full Model is opt-in. It offloads transformer blocks to system RAM,
              uses more RAM, and disables previews. Tested on a 3090; physical 8 GB cards are not verified.</p>}
          <p>Sets 256px, batch/accumulation one, BF16 Adafactor at 0.0001, Linear, cached captions and no previews. {officialMossEdit ? 'Use one dataset with two fixed reference folders and default reference handling. You can choose 256px or 768px.' : 'For Base, 768px and 1024px both support one 1024px preview row with a constant schedule.'}</p>
        </div>
      )}
      {jobConfig.config.process[0].network?.type == 'lokr' && (
        <>
        <Checkbox label="Full-rank LoKr" checked={jobConfig.config.process[0].network?.lokr_full_rank ?? false}
          onChange={value => setJobConfig(value, 'config.process[0].network.lokr_full_rank')} />
        {!jobConfig.config.process[0].network?.lokr_full_rank && <NumberInput label="Linear Rank"
          value={jobConfig.config.process[0].network?.linear ?? 8} min={1} max={1024}
          onChange={value => {
            setJobConfig(value, 'config.process[0].network.linear');
            setJobConfig(value, 'config.process[0].network.linear_alpha');
          }} />}
        <SelectInput
          label="LoKr Factor"
          value={`${jobConfig.config.process[0].network?.lokr_factor ?? -1}`}
          onChange={value => setJobConfig(parseInt(value), 'config.process[0].network.lokr_factor')}
          options={[
            { value: '-1', label: 'Auto' },
            { value: '4', label: '4' },
            { value: '8', label: '8' },
            { value: '16', label: '16' },
            { value: '32', label: '32' },
          ]}
        />
        </>
      )}
      {jobConfig.config.process[0].network && (jobConfig.config.process[0].network?.type == 'lora' || jobConfig.config.process[0].network?.type == 'loha' || isCustomComponent(mossProcess.network?.type)) && (
        <>
          <NumberInput
            label="Linear Rank"
            value={jobConfig.config.process[0].network.linear}
            onChange={value => {
              console.log('onChange', value);
              setJobConfig(value, 'config.process[0].network.linear');
              setJobConfig(value, 'config.process[0].network.linear_alpha');
            }}
            placeholder="eg. 16"
            min={0}
            max={1024}
            required
          />
          {jobConfig.config.process[0].network?.type === 'lora' && (
            <>
              <TextInput
                label="Pretrained MOSS LoRA (.safetensors)"
                value={jobConfig.config.process[0].network.pretrained_lora_path ?? ''}
                docKey="network.pretrained_lora_path"
                onChange={value => setJobConfig(value || undefined, 'config.process[0].network.pretrained_lora_path')}
              />
              <NumberInput label="LoRA activation dropout" docKey="network.dropout" min={0} max={0.999}
                value={jobConfig.config.process[0].network.dropout ?? 0}
                onChange={value => setJobConfig(value ?? 0, 'config.process[0].network.dropout')} />
            </>
          )}
          {!isVideoModel && <>
            <TargetNameField label="Only train matching adapter modules"
              values={jobConfig.config.process[0].network.network_kwargs?.only_if_contains}
              onCommit={parts => setJobConfig(parts.length ? parts : null, 'config.process[0].network.network_kwargs.only_if_contains')} />
            <TargetNameField label="Exclude matching adapter modules"
              values={jobConfig.config.process[0].network.network_kwargs?.ignore_if_contains}
              onCommit={parts => setJobConfig(parts, 'config.process[0].network.network_kwargs.ignore_if_contains')} />
          </>}
          {disableSections.includes('network.conv') ? null : (
            <NumberInput
              label="Conv Rank"
              value={jobConfig.config.process[0].network.conv}
              onChange={value => {
                console.log('onChange', value);
                setJobConfig(value, 'config.process[0].network.conv');
                setJobConfig(value, 'config.process[0].network.conv_alpha');
              }}
              placeholder="eg. 16"
              min={0}
              max={1024}
            />
          )}
        </>
      )}
    </Card>
  );
}
