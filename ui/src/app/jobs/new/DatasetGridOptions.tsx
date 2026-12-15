"use client";
import { Checkbox, NumberInput, SelectInput, TextInput } from '@/components/formInputs';
import { DatasetConfig } from '@/types';

export default function DatasetGridOptions({dataset,update}: {
  dataset: DatasetConfig; update: (next: DatasetConfig) => void;
}) {
  const choice = dataset.buckets === undefined ? 'prior' : dataset.buckets ? 'aspect' : 'square';
  return <details className="mb-3 text-sm">
    <summary>Manifest, resolution and batching options</summary>
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-2">
      <TextInput label="AI Toolkit JSON manifest path" value={dataset.dataset_path ?? ''}
        placeholder="Optional path-keyed JSON manifest"
        onChange={value => update({ ...dataset, dataset_path: value || undefined, folder_path: value ? '' : dataset.folder_path })} />
      <SelectInput label="Image sizing" value={choice}
        options={[
          {value:'prior',label:'Keep the existing Kohaku planner'},{value:'aspect',label:'Bucket by aspect ratio'},
          {value:'square',label:'Square crops without buckets'},
        ]}
        onChange={value => update({
          ...dataset, buckets: value === 'prior' ? undefined : value === 'aspect',
          bucket_tolerance: value === 'aspect' ? dataset.bucket_tolerance : undefined,
          random_crop: value === 'square' ? dataset.random_crop : undefined,
          random_scale: value === 'square' ? dataset.random_scale : undefined,
          scale: value === 'square' ? dataset.scale : undefined,
          batch_size: value === 'square' ? undefined : dataset.batch_size,
        })} />
      {choice==='aspect' && <NumberInput label="Bucket size step" min={16}
        value={dataset.bucket_tolerance ?? 64}
        onChange={value => update({ ...dataset, bucket_tolerance: value ?? undefined })} />}
      {choice!=='square' && <NumberInput label="Dataset batch size (optional)" min={1}
        value={dataset.batch_size ?? null} placeholder="Use the job batch size"
        onChange={value => update({ ...dataset, batch_size: value ?? undefined })} />}
      {choice==='square' && <>
        <Checkbox label="Random crop" checked={dataset.random_crop ?? false}
          onChange={value => update({ ...dataset, random_crop: value, random_scale: value ? dataset.random_scale : false })} />
        {dataset.random_crop && <>
          <Checkbox label="Random crop scale" checked={dataset.random_scale ?? false}
            onChange={value => update({ ...dataset, random_scale: value })} />
          <NumberInput label="Crop source scale" min={.01} max={8} value={dataset.scale ?? 1}
            onChange={value => update({ ...dataset, scale: value ?? 1 })} />
          <p className="text-gray-400">Live random crops require disk latent caching to be off.</p>
        </>}
      </>}
      <Checkbox label="Precache this dataset’s text" checked={dataset.cache_text_embeddings ?? false}
        onChange={value => update({ ...dataset, cache_text_embeddings: value || undefined })} />
    </div>
  </details>;
}
