import numpy as np
from torch.utils.data import Dataset
import pytorch_lightning as pl
from torch.utils.data import DataLoader

class SimulationDataset(Dataset):
    def __init__(self, datasets, intervention_sets):
        super(SimulationDataset, self).__init__()
        self.datasets = datasets
        self.intervention_sets = intervention_sets 

        self.load_data()
    
    def load_data(self):
        self.data = np.vstack(self.datasets)
        masks_list = list()
        for i, dataset in enumerate(self.datasets):
            targets = self.intervention_sets[i]
            mask = np.ones_like(dataset)
            if targets[0] != None:
                mask[:, targets] = 0 # 0 - intervened nodes, 1 - purely observed nodes

            masks_list.append(mask)
        
        self.masks = np.vstack(masks_list)
    
    def __getitem__(self, idx):
        return (
            self.data[idx].astype(np.float32),
            self.masks[idx].astype(np.float32),
        )

    def __len__(self):
        return len(self.data)
    
class InterventionDataset(Dataset):
    def __init__(self, data, intervention_targets, n_nodes):
        super(InterventionDataset, self).__init__()
        self.data = data
        self.intervention_targets = intervention_targets 

        self.masks = np.ones((self.data.shape[0], n_nodes))
        if self.intervention_targets[0] != None:    
            self.masks[:, self.intervention_targets] = 0

    def __getitem__(self, idx):
        return (
            self.data[idx].astype(np.float32),
            self.masks[idx].astype(np.float32)
        )
    
    def __len__(self):
        return len(self.data)
    
class SequentialCombinedLoader:
    """Fit-loop compatible: acts like ONE dataloader but yields split-aware batches."""
    def __init__(self, loaders, split_names=None):
        self.loaders = loaders
        self.split_names = split_names or [str(i) for i in range(len(loaders))]

    def __iter__(self):
        for dl_idx, loader in enumerate(self.loaders):
            split_name = self.split_names[dl_idx]
            for local_idx, batch in enumerate(loader):
                # mimic the info you'd want from CombinedLoader
                yield {
                    "batch": batch,
                    "split_name": split_name,
                    "dataloader_idx": dl_idx,
                    "local_idx": local_idx,
                    "local_max_len": len(loader)
                }, local_idx

    def __len__(self):
        return sum(len(loader) for loader in self.loaders)


class plDataModule(pl.LightningDataModule):
    def __init__(self, train_splits, val_splits, batch_size=128):
        super().__init__()
        self.train_splits = train_splits
        self.val_splits = val_splits
        self.batch_size = batch_size

    def train_dataloader(self):
        loaders = [
            DataLoader(
                ds,
                batch_size=self.batch_size,
                shuffle=False,  # ensures order within each split
                pin_memory=True,
                drop_last=False,
            )
            for ds in self.train_splits
        ]
        split_names = [f"split_{k}" for k in range(len(loaders))]
        return SequentialCombinedLoader(loaders, split_names=split_names)
    
    def val_dataloader(self):
        loaders = [
            DataLoader(
                ds,
                batch_size=self.batch_size,
                shuffle=False,  # ensures order within each split
                pin_memory=True,
                drop_last=False,
            )
            for ds in self.val_splits
        ]
        split_names = [f"split_{k}" for k in range(len(loaders))]
        return SequentialCombinedLoader(loaders, split_names=split_names)