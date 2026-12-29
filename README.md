# Arabic Sign Language Recognition (KArSL, 20 words)

This project recognises **20 Arabic sign language words** from video. We compare several neural networks, from a simple MLP to a **TCN + BiGRU**, and run the best one live on a laptop camera.

**Main result:** the TCN + BiGRU reaches **91.5%** accuracy on people it never saw during training.

**Team:** Noura Hesham, Adham Mahmoud
**Supervisors:** Prof. M. Waleed Fakhr, TA Rokaya Tehewy

## Contents

- [Results](#results)
- [Live demo](#live-demo)
- [Dataset](#dataset)
- [The 20 words](#the-20-words)
- [The models](#the-models)
- [Project files](#project-files)
- [Running the notebooks](#running-the-notebooks)
- [Limitations](#limitations)
- [Next steps](#next-steps)

## Results

We test every model in two ways:

- **Known signers:** the official test split, with new videos of the same three people used in training.
- **New signers:** leave-one-signer-out (LOSO). Train on two people, test on the third, and repeat for each person. **This is the number that matters**, because a useful system must work for new people.

| Model | Notebook | Known signers | Signer 01 | Signer 02 | Signer 03 | **New signers, overall** |
|---|---|---|---|---|---|---|
| **TCN + BiGRU** | `CNN/09` | **100%** | **92.2%** | **85.2%** | **97.4%** | **91.5%** |
| MLP on landmarks | `MLP/(2)` | 99.6% | 86.4% | 82.7% | 92.7% | 87.0% |
| LSTM on landmarks | `CNN/07` | 99.6% | 83.5% | 72.3% | 92.7% | 82.7% |
| Hybrid LSTM, hand crops + landmarks | `CNN/07` | 100% | 70.9% | 61.3% | 73.2% | 68.4% |
| BiLSTM on 48-frame landmarks | not in this repo | 100% | 69.4% | 65.4% | 64.0% | 66.3% |
| Skeleton CNN + LSTM | `CNN/08` | 99.8% | 63.2% | 67.2% | 67.6% | 66.0% |
| Hand-crop ResNet18 + LSTM | `CNN/06` | 100% | 61.6% | 45.9% | 69.1% | 58.7% |
| Grid CNN, full frames | `CNN/05` | 100% | 37.1% | 28.8% | 38.8% | 34.8% |

What we learned:

- Every model is almost perfect on known signers, so that test cannot tell them apart.
- The three best models all read landmark coordinates; every model that uses images scored below 70% on new people.
- Landmarks alone are not enough: the 48-frame BiLSTM uses the same recordings as the TCN + BiGRU but reached only 66.3%.
- The hardest word is "grill" (يشوي), which is often read as "plow" (يحرث).

The MLP used 2,879 of the 2,974 videos, because its run read an out-of-date file list. This does not change the ranking.

## Live demo

**Video demo:** [Watch the live demo](https://drive.google.com/drive/folders/1Zitq2wL2rbtXhk3nrOoCUmD1xSRZbarZ?usp=sharing)

The TCN + BiGRU runs live on a laptop camera. It needs a webcam and a desktop screen. It does not need a GPU, and the trained models are already in this repository.

### Install (first time only)

Run these commands from the project folder. They are written for Linux, where the app was tested.

```bash
python3 -m venv live/.venv
live/.venv/bin/pip install -r live/requirements.txt
```

### Start

```bash
live/.venv/bin/python live/live_camera.py
```

### Make a sign

1. Sit far enough back that your waist is visible, with good light.
2. Wait until the window says **Ready**.
3. Raise your hands, make **one** sign, then lower your hands.
4. The word appears, with its confidence. Below 50% the app shows that it is not sure.

### Keys

| Key | Action |
|---|---|
| `Q` or `Esc` | Quit |
| `H` | Switch between right-handed and left-handed |
| `C` | Clear the results |
| `+` / `-` | Move the rest line up or down |
| `T` | Test mode: the app asks for random words and keeps score |
| `N` | Skip to the next word in test mode |

The **rest line** is the height your hands must go below to finish a sign.

### Options

| Option | Meaning | Default |
|---|---|---|
| `--source` | Camera number or path to a video file | `0` |
| `--left-handed` | Start in left-handed mode | off |
| `--rest-line` | Rest line, in shoulder-widths below the shoulders | `1.0` |
| `--min-confidence` | Below this, the answer is shown as not sure | `0.5` |
| `--models` | Folder that holds `model_seed*.pt` | `live/models/tcn_bigru` |

### If something goes wrong

| Message or problem | What to do |
|---|---|
| "Too dark" | Turn on a light |
| "Move back" | Move back or tilt the screen until your waist is visible |
| "I cannot see your hand" | Use more light, sign more slowly, or move back |
| "Too long" | Lower your hands and try again; one sign can last up to 5 seconds |
| The sign never finishes | Lower your hands further, or move the rest line up with `+` |
| The camera does not open | Close other apps that use it, or try `--source 1` |

### About the saved session

`live/results/` holds scores saved by test mode. The session in it was a casual try by a team member who does not know sign language and had learnt only a few of the words. It shows that the system works live. **It is not a measure of accuracy.**

## Dataset

We use a 20-word part of **KArSL**, an Arabic sign language video dataset: signs 0171 to 0190.

| Signer | Training | Test | Total |
|---|---|---|---|
| 01 | 844 | 160 | 1,004 |
| 02 | 851 | 160 | 1,011 |
| 03 | 799 | 160 | 959 |
| **All** | **2,494** | **480** | **2,974** |

The data is on Google Drive, not in this repository:

- [Project folder: landmarks, models and results](https://drive.google.com/drive/folders/1JNw0Ww5xkbVNgAUUsOF9q2iJI89gwmS8?usp=drive_link)
- [KArSL-502 videos](https://drive.google.com/drive/folders/1R8ZI6a1xgRNqUThDFA-X4RT7FJh9WeRr?usp=sharing)

## The 20 words

| ID | Arabic | English | ID | Arabic | English |
|---|---|---|---|---|---|
| 0171 | يبني | build | 0181 | يفكر | think |
| 0172 | يكسر | break | 0182 | يساعد | help |
| 0173 | يمشي | walk | 0183 | يدخن | smoke |
| 0174 | يحب | love | 0184 | يدعم | support |
| 0175 | يكره | hate | 0185 | يختار | choose |
| 0176 | يشوي | grill | 0186 | ينادي | call |
| 0177 | يحرث | plow | 0187 | يتنامى | grow |
| 0178 | يزرع | plant | 0188 | يصبغ | dye |
| 0179 | يسقي | irrigate | 0189 | يقف | stand |
| 0180 | يحصد | harvest | 0190 | يستحم | bathe |

## The models

### TCN + BiGRU (best model)

```
video
  -> 48 frames, 55 body and hand points per frame (MediaPipe)
  -> centred on the shoulders, missed hands filled in, resampled to 32 steps
  -> 153 features per step: positions, hand shape, finger distances, speeds
  -> linear layer (192)
  -> TCN: 3 residual convolutions, kernel 5, dilation 1, 2, 4
  -> BiGRU: 96 units in each direction
  -> mean + max pooling -> softmax over 20 words
```

- The **TCN** finds short movements. The **BiGRU** follows their order over the whole sign.
- It has 759,380 parameters.
- Training runs for 80 epochs with AdamW, a one-cycle learning rate, label smoothing and mixup.
- Augmentation imitates new people: rotation, scaling, shifting, timing changes and small noise.
- The final answer averages 3 models, each looking at 9 views of the video.

### MLP

It reads hand landmarks from 30 frames, 90 numbers per frame, flattened into 2,700 inputs. Dense layers of 512, 256 and 128 units lead to a softmax. It has 1,552,788 parameters and trained in under 4 minutes.

### Skeleton CNN + LSTM

It draws each of 30 frames as a 128 × 128 stick figure on a black background. A small CNN reads each image, and a bidirectional LSTM (128 units each way) reads the sequence. It has 866,084 parameters.

### Earlier experiments

- **Grid CNN:** nine frames combined into one 3 × 3 image.
- **Hand-crop ResNet18 + LSTM:** features from a frozen ResNet18 on hand crops, read by an LSTM.
- **Hybrid LSTM:** those crop features joined with hand landmarks, plus a landmarks-only version.

## Project files

```
MLP/
  (01)Extraction_Landmarks(1)(1).ipynb                 first landmark extraction
  KArSL_Resume_MediaPipe_Extraction(4)(1).ipynb        full extraction, can be resumed
  (2)MLP.ipynb                                         MLP training and evaluation
CNN/
  04_Extraction_Frames_Grid (1).ipynb                  frames and 3x3 grid images
  05_CNN_Grid_Train.ipynb                              grid CNN and frame-level CNN
  06_Hand_Crop_ResNet_LSTM.ipynb                       hand crops, ResNet18, LSTM
  07_Hybrid_Crop_Landmarks_LSTM.ipynb                  crops + landmarks, LSTM
  08_Skeleton_CNN_LSTM.ipynb                           skeleton images, CNN, LSTM
  09_TCN_BiGRU_Landmarks.ipynb                         TCN + BiGRU (best model)
  comparison.csv                                       results up to notebook 08
live/
  live_camera.py                                       live camera app
  requirements.txt                                     packages for the app
  models/                                              trained models and MediaPipe files
  results/                                             scores saved by test mode
```

## Running the notebooks

The notebooks were written for **Google Colab** with Google Drive.

1. Get access to the Drive folders above and add them to your Drive.
2. Open a notebook in Colab. For notebooks 05, 06, 08 and 09, choose **Runtime > Change runtime type > T4 GPU**.
3. Check the folder paths in the configuration cell.
4. Run all cells. Long steps save their progress, so you can run them again after a disconnect.

Run them in this order:

| To get | Run |
|---|---|
| MLP | `KArSL_Resume_MediaPipe_Extraction`, then `(2)MLP` |
| Grid CNN | `04`, then `05` |
| Hybrid LSTM | the MLP extraction and `06`, then `07` |
| Skeleton CNN + LSTM | `08` (does its own extraction) |
| TCN + BiGRU | `09` (reads 48-frame landmarks from Drive) |

Three things to know:

- **Notebook 06 has a clean-up cell** that can delete the grid images on Drive. It asks you to type `DELETE` first.
- **Notebook 09 needs the 48-frame landmarks** in `BiLSTM_48_Frames/landmarks` on Drive. The notebook that created them is not in this repository.
- **Notebooks 04 to 09 are saved without outputs.** Their results are in the Drive project folder.

## Limitations

- There are only three signers, so each new-signer score depends on one person.
- The vocabulary is 20 separate words, not full sentences.
- For signer 02, the TCN + BiGRU misses all 50 "grill" videos and gets "choose" right 19% of the time.
- Features, augmentation and architecture changed together in notebook 09, so we cannot say which one helped most.
- Live accuracy has not been measured with people who know the signs.

## Next steps

1. Record more signers.
2. Study "grill" and "choose" for signer 02.
3. Switch off one part of the TCN + BiGRU at a time to see what matters.
4. Train the MLP again on all 2,974 videos.
5. Test the live app with fluent signers.
