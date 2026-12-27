"""Synthetic checks; these do not reproduce the historical research results."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def load_notebook(name):
    notebook = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
    nbformat.validate(notebook)
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
            if cell.metadata.get('role') in {'setup', 'definitions'}:
                exec(compile(cell.source, name, 'exec'), namespace)
    namespace['DEVICE'] = torch.device('cpu')
    return namespace


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load_notebook('barebones_fraction.ipynb')

    def test_all_notebooks_are_valid_and_unexecuted(self):
        for path in (ROOT / 'notebooks').glob('*.ipynb'):
            n = nbformat.read(path, as_version=4); nbformat.validate(n)
            for cell in n.cells:
                if cell.cell_type == 'code':
                    ast.parse(cell.source)
                    self.assertEqual(cell.outputs, [])
                    self.assertIsNone(cell.execution_count)
            ns = load_notebook(path.name)
            self.assertEqual(ns['LABELS'][12], 'primary')

    def test_label_formats_and_split_overlap(self):
        parse = self.ns['parse_tags']
        self.assertEqual(parse("['primary', 'clear']"), parse('primary clear'))
        self.assertEqual(self.ns['encode_tags'](['primary', 'haze']).sum(), 2)
        with self.assertRaises(ValueError): parse('unknown_label')
        for path, count in [(ROOT / 'data/train_v2.csv',40479), (ROOT / 'archive/train_classes.csv',13493)]:
            self.assertEqual(len(self.ns['read_manifest'](path)), count)
        frame = pd.DataFrame({'image_name':['train_1']})
        with self.assertRaises(ValueError): self.ns['check_splits'](frame, frame)

    def test_transforms_and_missing_images(self):
        rng = np.random.default_rng(101)
        image = Image.fromarray(rng.integers(0,256,(256,256,3),dtype=np.uint8))
        train, val = self.ns['get_transforms'](True)
        self.assertTrue(torch.equal(val(image), val(image)))
        self.assertFalse(torch.equal(train(image), train(image)))
        self.assertEqual(tuple(train(image).shape), (3,224,224))
        with tempfile.TemporaryDirectory() as temp:
            frame = pd.DataFrame({'image_name':['missing'],'list_tags':[['primary']]})
            with self.assertRaises(FileNotFoundError): self.ns['AmazonDataset'](frame,temp,val)

    def test_pretrained_selection_and_trainable_backbone(self):
        real_resnet = self.ns['models'].resnet18
        observed = []
        def offline_resnet(*,weights):
            observed.append(weights)
            return real_resnet(weights=None)
        with patch.object(self.ns['models'],'resnet18',side_effect=offline_resnet):
            model = self.ns['get_model'](True)
        self.assertEqual(observed,[self.ns['ResNet18_Weights'].IMAGENET1K_V1])
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(model.fc[4].out_features,17)

    def test_metrics_and_empty_classes(self):
        targets=np.zeros((4,17),dtype=int); probs=np.zeros((4,17))
        targets[:,0]=[1,1,0,0];probs[:,0]=[.9,.1,.8,.1]
        table=self.ns['label_metrics'](probs,targets,.2)
        row=table.iloc[0]
        self.assertEqual((row.tp,row.tn,row.fp,row.fn),(1,1,1,1))
        self.assertAlmostEqual(row.f1,.5)
        self.assertAlmostEqual(row.f2,.5)
        self.assertEqual(table.iloc[1].f1,0)
        thresholds=self.ns['find_thresholds'](probs,targets)
        self.assertEqual(thresholds.shape,(17,))
        self.assertGreaterEqual(self.ns['sample_f2'](targets,probs,thresholds),self.ns['sample_f2'](targets,probs,.2))

    def test_actual_training_step_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);image_dir=root/'images';image_dir.mkdir()
            rng=np.random.default_rng(17)
            for i in range(4): Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8)).save(image_dir/f'train_{i}.jpg')
            frame=pd.DataFrame({'image_name':[f'train_{i}' for i in range(4)],'list_tags':[['primary','clear']]*4})
            _,transform=self.ns['get_transforms'](False)
            ds=self.ns['AmazonDataset'](frame,image_dir,transform)
            loader=DataLoader(ds,batch_size=2,shuffle=False)
            model=self.ns['get_model'](False)
            before=model.conv1.weight.detach().clone()
            history,probs,targets=self.ns['train_model'](model,loader,loader,root/'run',1,1e-4,{'test':'synthetic'})
            self.assertFalse(torch.equal(before,model.conv1.weight))
            _,reloaded,_=self.ns['run_epoch'](model,loader,torch.nn.BCELoss())
            np.testing.assert_allclose(reloaded,probs,rtol=1e-6,atol=1e-7)
            self.assertEqual(probs.shape,(4,17))
            self.assertEqual(json.loads((root/'run/run.json').read_text())['best_epoch'],1)
            with self.assertRaises(FileExistsError):self.ns['train_model'](model,loader,loader,root/'run',1,1e-4,{})

    def test_best_epoch_is_retained_when_last_epoch_is_worse(self):
        with tempfile.TemporaryDirectory() as temp:
            model=torch.nn.Linear(2,2)
            targets=np.ones((2,17))
            values=iter([(1.,np.full((2,17),.4),targets),(.2,np.full((2,17),.8),targets),
                         (1.,np.full((2,17),.5),targets),(.9,np.full((2,17),.3),targets)])
            original=self.ns['run_epoch']
            self.ns['run_epoch']=lambda *a,**k: next(values)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning)
                    _,probs,_=self.ns['train_model'](model,None,None,Path(temp)/'run',2,1e-4,{})
                np.testing.assert_allclose(probs,.8)
                self.assertEqual(json.loads((Path(temp)/'run/run.json').read_text())['best_epoch'],1)
            finally:self.ns['run_epoch']=original

    def test_new_split_is_shared_reproducible_and_disjoint(self):
        spec=importlib.util.spec_from_file_location('prepare',ROOT/'scripts/prepare_splits.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            train,fraction,val=mod.prepare(ROOT/'data/train_v2.csv',root/'one')
            mod.prepare(ROOT/'data/train_v2.csv',root/'two')
            for p in (root/'one').iterdir():self.assertEqual(p.read_bytes(),(root/'two'/p.name).read_bytes())
            self.assertFalse({r['image_name'] for r in train}&{r['image_name'] for r in val})
            self.assertTrue({r['image_name'] for r in fraction}<={r['image_name'] for r in train})
            self.assertEqual(len(train)+len(val),40479)


if __name__ == '__main__': unittest.main(verbosity=2)
