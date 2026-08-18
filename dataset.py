import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
import config

dataset_name = config.HF_DATASET_NAME
dataset = load_dataset(dataset_name)

class HuggingFaceSpeechDataset(Dataset):
    def __init__(self, tokenizer, sample_rate=16000, split="train", transform=None, max_examples=None, max_text_length=None):    
        self.dataset = dataset[split]
        self.sample_rate = sample_rate
        self.tokenizer = tokenizer

        if max_text_length is not None or max_examples is not None:
            filtered_indices = []
            count = 0
            for i in range(len(self.dataset)):
                item = self.dataset[i]
                text = item.get("transcription", "")
                if text is None: text = ""
                if max_text_length is not None and len(text) > max_text_length:
                    continue
                    
                filtered_indices.append(i)
                count += 1
                if max_examples is not None and count >= max_examples:
                    break 
            self.dataset = self.dataset.select(filtered_indices)
                
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        audio = item["audio"]
    
        samples = audio.get_all_samples()
        audio_array = samples.data
        sr = samples.sample_rate
    
        waveform = audio_array.to(torch.float32)
    
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)
            
        if sr != self.sample_rate:
            waveform = waveform.unsqueeze(0)
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
            waveform = waveform.squeeze(0)

        text = item.get("transcription", "")
        if text is None:
            text = ""
        text = text.upper() 
        encoded = self.tokenizer.encode(text) 
        input_ids = torch.tensor(encoded.ids, dtype=torch.long)
            
        return {
            "audio": waveform,
            "input_ids": input_ids,
            "text": text
        }
        
class VoiceCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        
    def __call__(self, batch):   
        audio_list = [item['audio'] for item in batch]
        padded_audio = pad_sequence(audio_list, batch_first=True, padding_value=0.0)
        input_ids_list = [item['input_ids'] for item in batch]
        texts = [item['text'] for item in batch]
        
        pad_id = self.tokenizer.token_to_id(config.PAD_TOKEN)
        if pad_id is None:
            pad_id = 0
        padded_input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id)
        
        return {
            "audio": padded_audio,
            "input_ids": padded_input_ids,
            "text": texts,
            "audio_lengths": torch.tensor([len(x) for x in audio_list], dtype=torch.long),
            "target_lengths": torch.tensor([len(x) for x in input_ids_list], dtype=torch.long)
        }
        
def get_dataloaders(
    tokenizer,
    sample_rate=config.SAMPLE_RATE,
    batch_size=config.BATCH_SIZE, 
    num_workers=config.NUM_WORKERS, 
    max_examples=config.OVERFIT_NUM_EXAMPLES,
    max_text_length=config.OVERFIT_MAX_TEXT_LENGTH, 
):   
    train_dataset = HuggingFaceSpeechDataset(
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        split="train",
        max_examples=max_examples,
        max_text_length=max_text_length
    )
    test_dataset = HuggingFaceSpeechDataset(
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        split="test",
        max_examples=max_examples,
        max_text_length=max_text_length
    )    
    collator = VoiceCollator(tokenizer)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        collate_fn=collator,
        # pin_memory=PIN_MEMORY
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        collate_fn=collator,
        # pin_memory=PIN_MEMORY
    )   
    return train_loader, test_loader
    