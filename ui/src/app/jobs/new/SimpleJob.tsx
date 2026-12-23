'use client';
import { useMemo } from 'react';
import { modelArchs, ModelArch, jobTypeOptions } from './options';
import type { JobConfig } from '@/types';
import AddSingleImageModal from '@/components/AddSingleImageModal';
import SampleJobCard from './SampleJobCard';
import DatasetsJobCard from './DatasetsJobCard';
import AdvancedJobCard from './AdvancedJobCard';
import TrainingJobCard from './TrainingJobCard';
import SaveJobCard from './SaveJobCard';
import SliderJobCard from './SliderJobCard';
import TargetJobCard from './TargetJobCard';
import MultistageJobCard from './MultistageJobCard';
import QuantizationJobCard from './QuantizationJobCard';
import ModelJobCard from './ModelJobCard';
import JobJobCard from './JobJobCard';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  status: 'idle' | 'saving' | 'success' | 'error';
  handleSubmit: (event: React.FormEvent<HTMLFormElement>) => void;
  runId: string | null;
  gpuIDs: string | null;
  setGpuIDs: (value: string | null) => void;
  gpuList: any;
  datasetOptions: any;
};

export default function SimpleJob({
  jobConfig,
  setJobConfig,
  handleSubmit,
  status,
  runId,
  gpuIDs,
  setGpuIDs,
  gpuList,
  datasetOptions,
}: Props) {
  const modelArch = useMemo(() => {
    return modelArchs.find(a => a.name === jobConfig.config.process[0].model.arch) as ModelArch;
  }, [jobConfig.config.process[0].model.arch]);

  const jobType = useMemo(() => {
    return jobTypeOptions.find(j => j.value === jobConfig.config.process[0].type);
  }, [jobConfig.config.process[0].type]);

  const disableSections = useMemo(() => {
    let sections: string[] = [];
    if (modelArch?.disableSections) {
      sections = sections.concat(modelArch.disableSections);
    }
    if (jobType?.disableSections) {
      sections = sections.concat(jobType.disableSections);
    }
    return sections;
  }, [modelArch, jobType]);

  const isVideoModel = !!(modelArch?.group === 'video');
  const officialMossEdit = ['moss_image:edit', 'moss_image:base_edit'].includes(jobConfig.config.process[0].model.arch);
  const mossProcess = jobConfig.config.process[0];
  const isMoss = officialMossEdit || ['moss_image', 'moss_image:base'].includes(mossProcess.model.arch);
  const intelProfile = gpuList.some((gpu: { memoryMiB?: number }) => typeof gpu.memoryMiB === 'number');
  const arcEdit = mossProcess.kohaku_options?.ARC_XPU_EDIT === true;
  const arcFullExperimental = mossProcess.network?.type === 'full' &&
    mossProcess.kohaku_options?.ARC_XPU_FULL === true;
  const arcFullProbe = mossProcess.network?.type === 'full' &&
    mossProcess.kohaku_options?.ARC_XPU_FULL_PROBE === true;
  const numTopCards = useMemo(() => {
    let count = 4; // job settings, model config, target config, save config
    if (modelArch?.additionalSections?.includes('model.multistage')) {
      count += 1; // add multistage card
    }
    if (!disableSections.includes('model.quantize')) {
      count += 1; // add quantization card
    }
    if (!disableSections.includes('slider')) {
      count += 1; // add slider card
    }
    return count;
  }, [modelArch, disableSections]);

  let topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 xl:grid-cols-4 gap-6';

  if (numTopCards == 5) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-6';
  }
  if (numTopCards == 6) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-3 2xl:grid-cols-6 gap-6';
  }

  return (
    <>
      <form onSubmit={handleSubmit} className="space-y-8">
        <div className={topBarClass}>
          <JobJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} runId={runId} gpuIDs={gpuIDs} setGpuIDs={setGpuIDs} gpuList={gpuList} disableSections={disableSections} />

          {/* Model Configuration Section */}
          <ModelJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} runId={runId} modelArch={modelArch} officialMossEdit={officialMossEdit} mossProcess={mossProcess} intelProfile={intelProfile} arcEdit={arcEdit} />
          {disableSections.includes('model.quantize') ? null : (
            <QuantizationJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} isMoss={isMoss} mossProcess={mossProcess} modelArch={modelArch} officialMossEdit={officialMossEdit} />
          )}
          {modelArch?.additionalSections?.includes('model.multistage') && (
            <MultistageJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} />
          )}
          <TargetJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} runId={runId} disableSections={disableSections} isVideoModel={isVideoModel} officialMossEdit={officialMossEdit} isMoss={isMoss} mossProcess={mossProcess} intelProfile={intelProfile} arcFullExperimental={arcFullExperimental} arcFullProbe={arcFullProbe} />
          {!disableSections.includes('slider') && (
            <SliderJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} />
          )}
          <SaveJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} />
        </div>
        <div>
          <TrainingJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} runId={runId} modelArch={modelArch} disableSections={disableSections} isVideoModel={isVideoModel} officialMossEdit={officialMossEdit} isMoss={isMoss} mossProcess={mossProcess} />
        </div>
        <div>
          <AdvancedJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} />
        </div>
        <div>
          <DatasetsJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} datasetOptions={datasetOptions} modelArch={modelArch} officialMossEdit={officialMossEdit} isMoss={isMoss} />
        </div>
        <div>
          <SampleJobCard jobConfig={jobConfig} setJobConfig={setJobConfig} modelArch={modelArch} isVideoModel={isVideoModel} officialMossEdit={officialMossEdit} />
        </div>

        {status === 'success' && <p className="text-green-500 text-center">Training saved successfully!</p>}
        {status === 'error' && <p className="text-red-500 text-center">Error saving training. Please try again.</p>}
      </form>
      <AddSingleImageModal />
    </>
  );
}
