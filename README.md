Reproducible material for **An Optimization-Based Inverse Solver to Accelerate the Marchenko Method - Wang N. and Alkhalifah T.**

## The repository is organized as follows:

**1produce_data**
- overthrust_M:            Calculating input and output data for NNs. 

--subroutine:
--anglegather
--imaging_overthrust_calf
--raymarchenko_overthrust_calf
--marchenko

**2test_data_NN**
- inputdata:          arrange for training, validation and test data: p0-
- outputdata:         arrange for training, validation and test data: f-
- create_mask.ipynb:  calculate time mask

**3preprocessing_file**
- inputdata1:          arrange for training(0.8%), validation(0.2%) and test data(99%): p0-
- outputdata1:         arrange for training(0.8%), validation(0.2%) and test data(99%): f-
- inputdata5:          arrange for training(4%), validation(1%) and test data(95%): p0-
- outputdata5:         arrange for training(4%), validation(1%) and test data(95%): f-
- inputdata10:         arrange for training(8%), validation(2%) and test data(90%): p0-
- outputdata10:        arrange for training(8%), validation(2%) and test data(90%): f-

**4train_NN_pred**
- main_mask.py :               The entry point of this project. It coordinates the overall workflow by calling functions from the other sub-programs.
- main_arrange_for_total.py:   Since the data is too large, we use this file to arrange for the total data.
- model.py:                    The architecture of the U-Net.
- train_mask.py:               Training process, validation process and predction process.

**5arrange_data_for_Marchenko_imaging**
- 1arrange_for_fminus.py: arrange f- from the prediction results
- 2cal_for_fplus.py:      calculate f+ by using f-
- 3imaging_for_oneout.py: carry out Marchenko imaging

**data_for_this_test**
- overthrust_M15_fz.npz:         Google drive link: `https://drive.google.com/file/d/1XdE8j1AnjmJ99Yi0f79GqrEW9jpPkfPE/view?usp=sharing`


## Environment

To ensure reproducibility of the results, we have provided a `environment-latest.yml` file. Ensure to have installed Anaconda
or Miniconda on your computer.

After that simply run:
```
./install_env-latest.sh
```
It will take some time, if at the end you see the word `Done!` on your terminal you are ready to go!


## Cite us 




