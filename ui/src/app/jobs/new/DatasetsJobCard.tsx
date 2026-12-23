import { defaultDatasetConfig } from './jobConfig';
import { objectCopy } from '@/utils/basic';
import Card from '@/components/Card';
import DatasetJobRow from './DatasetJobRow';
import DataComponentSelector from './DataComponentSelector';
import { X } from 'lucide-react';
import { FlipHorizontal2 } from 'lucide-react';
import { FlipVertical2 } from 'lucide-react';
import { TextInput } from '@/components/formInputs';
import { SelectInput } from '@/components/formInputs';
import { Checkbox } from '@/components/formInputs';
import { FormGroup } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import KohakuOptions from './KohakuOptions';
import SubjectBoostOptions from './SubjectBoostOptions';
import DatasetGridOptions from './DatasetGridOptions';
import type { JobConfig } from '@/types';
import type { ModelArch } from './options';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  datasetOptions: any;
  modelArch: ModelArch;
  officialMossEdit: boolean;
  isMoss: boolean;
};

export default function DatasetsJobCard({ jobConfig, setJobConfig, datasetOptions, modelArch, officialMossEdit, isMoss }: Props) {
  const train=jobConfig.config.process[0].train;
  const prioritySchedule = jobConfig.config.process[0].kohaku_options?.CAPTION_PRIORITY_SCHEDULE;
  const hasCaptionPriority = Array.isArray(prioritySchedule) && prioritySchedule.length > 0;
  return (
    <Card title="Datasets">
      <KohakuOptions group="dataset" jobConfig={jobConfig} setJobConfig={setJobConfig} />
      {isMoss && !officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true &&
        <DataComponentSelector kind="planner" label="Dataset resolution and crop planner" selected={train.planner_component} values={train.planner_component_params}
          setSelected={(value,params)=>setJobConfig({...train,planner_component:value,planner_component_params:params},'config.process[0].train')}
          setField={(name,value)=>setJobConfig(value,'config.process[0].train.planner_component_params.'+name)} />}
      {!officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true &&
       jobConfig.config.process[0].datasets.length > 1 &&
        <SelectInput label="Pool datasets" className="py-2"
          value={jobConfig.config.process[0].train.pool_datasets === undefined ? 'legacy' :
            jobConfig.config.process[0].train.pool_datasets ? 'pool' : 'separate'}
          options={[{value:'legacy',label:'Keep current behavior'},{value:'pool',label:'Pool compatible buckets'},
            {value:'separate',label:'Keep each bucketed source separate'}]}
          onChange={value => setJobConfig(value === 'legacy' ? undefined : value === 'pool',
                                           'config.process[0].train.pool_datasets')} />}

      <>
        {jobConfig.config.process[0].datasets.map((dataset, i) => (
          <DatasetJobRow key={i} dataset={dataset} i={i} jobConfig={jobConfig} setJobConfig={setJobConfig} datasetOptions={datasetOptions} modelArch={modelArch} officialMossEdit={officialMossEdit} isMoss={isMoss} hasCaptionPriority={hasCaptionPriority} />
        ))}
        <button
          type="button"
          onClick={() => {
            const newDataset = objectCopy(defaultDatasetConfig);
            // automaticallt add the controls for a new dataset
            const controls = modelArch?.controls ?? [];
            newDataset.controls = controls;
            setJobConfig([...jobConfig.config.process[0].datasets, newDataset], 'config.process[0].datasets');
          }}
          className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
        >
          Add Dataset
        </button>
      </>
    </Card>
  );
}
