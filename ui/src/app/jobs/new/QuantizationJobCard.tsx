import { useMemo } from 'react';
import type { ModelArch } from './options';
import { quantizationOptions } from './options';
import { defaultQtype } from './options';
import Card from '@/components/Card';
import { SelectInput } from '@/components/formInputs';
import type { JobConfig, GroupedSelectOption, SelectOption } from '@/types';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  isMoss: boolean;
  mossProcess: JobConfig['config']['process'][number];
  modelArch: ModelArch;
  officialMossEdit: boolean;
};

export default function QuantizationJobCard({ jobConfig, setJobConfig, isMoss, mossProcess, modelArch, officialMossEdit }: Props) {
  const stockUIntX = [7, 6, 5, 4, 3, 2].map(bits => ({
    value: bits === 4 ? 'stock_uint4' : `uint${bits}`,
    label: `UIntX ${bits}-bit (convert on load)`,
  }));
  const usingStockUIntX = isMoss && !officialMossEdit && mossProcess.model.quantize
    && stockUIntX.some(option => option.value === mossProcess.model.qtype);
  const transformerQuantizationOptions: GroupedSelectOption[] | SelectOption[] = useMemo(() => {
    if (isMoss) {
      const options: SelectOption[] = [
        { value: '', label: 'None' },
        { value: 'qfloat8', label: 'FP8 (weight only)' },
        { value: 'convrot8', label: 'INT8 ConvRot' },
        { value: 'uint4', label: 'W4A8 (prepared checkpoint)' },
      ];
      if (!officialMossEdit) {
        options.push({ value: 'int8', label: 'INT8 (weight only)' });
        options.push(...[7, 6, 5, 4, 3, 2].map(bits => ({
          value: bits === 4 ? 'stock_uint4' : `uint${bits}`,
          label: `UIntX ${bits}-bit (convert on load)`,
        })));
      }
      return options;
    }
    const hasARA = modelArch?.accuracyRecoveryAdapters && Object.keys(modelArch.accuracyRecoveryAdapters).length > 0;
    if (!hasARA) {
      return quantizationOptions;
    }
    let newQuantizationOptions = [
      {
        label: 'Standard',
        options: [quantizationOptions[0], quantizationOptions[1]],
      },
    ];

    // add ARAs if they exist for the model
    let ARAs: SelectOption[] = [];
    if (modelArch.accuracyRecoveryAdapters) {
      for (const [label, value] of Object.entries(modelArch.accuracyRecoveryAdapters)) {
        ARAs.push({ value, label });
      }
    }
    if (ARAs.length > 0) {
      newQuantizationOptions.push({
        label: 'Accuracy Recovery Adapters',
        options: ARAs,
      });
    }

    let additionalQuantizationOptions: SelectOption[] = [];
    // add the quantization options if they are not already included
    for (let i = 2; i < quantizationOptions.length; i++) {
      const option = quantizationOptions[i];
      additionalQuantizationOptions.push(option);
    }
    if (additionalQuantizationOptions.length > 0) {
      newQuantizationOptions.push({
        label: 'Additional Quantization Options',
        options: additionalQuantizationOptions,
      });
    }
    return newQuantizationOptions;
  }, [modelArch, isMoss, officialMossEdit]);


  return (
    <Card title="Quantization">
      <SelectInput
        label="Transformer"
        value={mossProcess.model.quantize ? (isMoss && mossProcess.model.qtype === 'float8' ? 'qfloat8' : mossProcess.model.qtype) : ''}
        onChange={value => {
          if (value === '') {
            setJobConfig(false, 'config.process[0].model.quantize');
            value = defaultQtype;
          } else {
            setJobConfig(true, 'config.process[0].model.quantize');
          }
          setJobConfig(value, 'config.process[0].model.qtype');
        }}
        options={transformerQuantizationOptions}
      />
      {usingStockUIntX && <p className="text-xs text-gray-400">
        Converts the frozen transformer from dense weights on load. Use 256px Base BF16 LoRA,
        AdamW with MSE, one image per update, ring streaming and no previews, masks or extra losses.
        Keep the same bit width when resuming. This is not a prepared W4A8 checkpoint.
      </p>}
      <SelectInput
        label={isMoss ? "Text Encoder Quantization (optional)" : "Text Encoder"}
        docKey={isMoss ? "moss.text_encoder_quantization" : null}
        value={jobConfig.config.process[0].model.quantize_te ? jobConfig.config.process[0].model.qtype_te : ''}
        onChange={value => {
          if (value === '') {
            setJobConfig(false, 'config.process[0].model.quantize_te');
            value = defaultQtype;
          } else {
            setJobConfig(true, 'config.process[0].model.quantize_te');
          }
          setJobConfig(value, 'config.process[0].model.qtype_te');
        }}
        options={isMoss ? quantizationOptions
          .filter(option => ["", "qfloat8", "convrot8", "uint4"].includes(option.value)
            || option.value === mossProcess.model.qtype_te && mossProcess.model.quantize_te)
          .map(option => ({
            ...option,
            label: option.value === "" ? "None (recommended with BF16 weights)"
              : option.value === "qfloat8" ? "Float8 (optional)"
              : option.value === "uint4" ? "W4A8 (requires pre-quantized weights)" : option.label,
          })) : quantizationOptions}
      />
    </Card>
  );
}
