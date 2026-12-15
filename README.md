# KNN-NCA-Pruning

## Dataset 
Data is from the [Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12) competition. File `train.csv` contains approximately 700k rows with a mix of categorical and numerical features, the last of which is `attrition` which is the value to predict. 

The value of `attrition` is 0 or 1. For this project, the task is to predict a value in `[0, 1]`, and the performance of the model will be scored using Area Under the ROC Curve (AUC). 

## Notebooks 

*  **KNN_NCA_Pruning.ipynb**: training loops for Neighborhood Component Analysis + K Nearest Neighbors at different levels of pruning
*  **MLP_Pruning.ipynb**: training loops for MLP at different levels of pruning
*  **MLP_skip_Pruning.ipynb**: training loops for MLP with skip connections at different levels of pruning
*  **Plotter.ipynb**: used to plot results over training for each level of pruning, and the final comparison between methods at each level of pruning. 

## Breakdown of Each Regression Method 

**MLP**: 

The inputs are encoded to 


The input data was embedded using the following scheme, inspired by [1], to produce input vectors of dimension 114: 
* For numerical inputs, PBLD Embedding is used to create embedding vectors of length 4. 
* For categorical inputs with fewer than or equal to 8 categories, one-hot encoding is used. 
* For categorical inputs with greater than 8 categories, an embedding layer with 8 dimensions is used. 

This input vector was then passed through an MLP with the following network to produce labels from 0 to 1 which predict `attrition`. 

```
self.network = nn.Sequential(
            # INPUT LAYERS
            nn.Linear(num_features,          128), nn.SiLU(),
            nn.Linear(         128,   latent_dim), nn.SiLU(),
            # LATENT LAYERS 
            nn.Linear(latent_dim, latent_dim), nn.Mish(), nn.Dropout(p=0.15),
            nn.Linear(latent_dim, latent_dim), nn.Mish(), nn.Dropout(p=0.15),
            nn.Linear(latent_dim, latent_dim), nn.Mish(), nn.Dropout(p=0.15),
            # OUTPUT LAYERS
            nn.Linear(latent_dim, 128), nn.SiLU(),
            nn.Linear(       128,  64), nn.SiLU(),
            nn.Linear(        64,   1), nn.Sigmoid()
        )
```

The network was trained using a latent dimension of `256` with the following criterion and optimizer: 

```
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(0.9, 0.95))
```


**MLP + Skip**: 

The same embedding and training methodology was used. The network was simply updated to have skip connections and batch norm in between each layer. 

```
def forward(self, x):
        # EMBEDDING CATEGORICAL AND NUMERICAL INPUTS 
        ...
        # PASSING THROUGH NETWORK 
        ...
        x = self.in_network(x)
        x = self.layer1(x) + x
        x = self.layer2(x) + x 
        x = self.layer3(x) + x 
        x = self.out_network(x)
        return x
```

where the layers were defined as follows: 

```
self.layer1 = nn.Sequential(nn.BatchNorm1d(latent_dim), nn.Linear(latent_dim, latent_dim), nn.Mish(), nn.Dropout(p=0.15))
self.layer2 = nn.Sequential(nn.BatchNorm1d(latent_dim), nn.Linear(latent_dim, latent_dim), nn.Mish(), nn.Dropout(p=0.15))
self.layer3 = nn.Sequential(nn.BatchNorm1d(latent_dim), nn.Linear(latent_dim, latent_dim), nn.Mish(), nn.Dropout(p=0.15))
```

**NCA + KNN**: 

The same embedding methodology as the previous 2 schemes. However, the original MLP with no skip connections was modified to produce an embedding vector (dimension 8 in experiments). 

The embedding vectors were trained to maximize the NCA objective which is defined as 

$$
\max_\theta \sum_{i=1}^{N}p_i 
$$

$$
p_i = \sum_{j\in C_i}p_{ij}
$$

where $$C_i$$ is the set of all indices in the dataset that share the same label as point `i`, 

$$
C_i = \{j : y_j = y_i,\ j\neq i\}
$$

$$ p_{ij} $$ can be thought of as the probability that point `i` is the neighbor of `j` and the overall objective is to maximize for every point `i` the probability of being neighbors with points that share the same label. 

$$
p_{ij} =
\frac{\exp(-d_{ij}^2)}
{\sum_{k\neq i}\exp(-d_{ik}^2)}
$$

This is accomplished by learning an embedding transformation that adjusts the relative distances between observations in the embedding space:

$$
d_{ij}^2 = \|z_i-z_j\|_2^2
$$

$$
z_i = f_\theta(x_i)
$$

For calculating AUC, the `KNeighborsClassifier` from `sklearn` was used to predict the probability of class 1 which was then used to label each point. 

```
knn = KNeighborsClassifier(n_neighbors=1000, metric='euclidean', weights='distance')
knn.fit(Z_train, ytr)
preds = knn.predict_proba(Z_val)[:, 1]
auc = roc_auc_score(yval, preds)
```

## Iterative Pruning Methodology 

For each network, the full model was trained for 15 epochs 3 times. The best model from amongst the 45 was then pruned by removing 10% of the lowest magnitude weights and the original starting weights were restored to the model. 
The model was then trained the same way with 10% of its weights pruned after each optimization step. The best of the 45 was pruned to the point of 20% of the weights being removed. 
This process continued until 90% of the weights were removed. 



## Training Performance 

**MLP**: 

Plotted below is the best training run (measured by highest AUC amongst the 15 epochs) for each level of pruning when using the MLP network to predict labels: 

<img width="1081" height="632" alt="mlp" src="https://github.com/user-attachments/assets/1fecb4e3-f180-45dc-bfb0-0532ee8d43d5" />

As you can see, there are many pruning levels which can outperform the full network, especially after only 1 epoch. 

Note that the training set for this competition was ample, so 1 epoch was typically sufficient to achieve near-best AUC. 

**MLP + Skip**: 

Plotted below is the best training run across each level of pruning, using the updated network with skip connections:

<img width="1081" height="632" alt="mlp_skip" src="https://github.com/user-attachments/assets/c5704533-5d52-47b5-a7f6-7d22f1e2c38c" />

The skip connections have caused overfitting to occur sooner and the effects of overfitting at different levels of pruning can be seen.  

**NCA + KNN**: 

Using KNNs to measure AUC is very time consuming so this plot shows the validation loss for different levels of pruning: 

<img width="1081" height="632" alt="nca" src="https://github.com/user-attachments/assets/abf52b0e-49de-4805-87f8-4525aff276f6" />

The increase in validation loss is most likely due to the network being overparameterized because over 200k parameters were used for a relatively simple task. 

## Final Results 

This plot shows the best AUC measurements at different levels of pruning. They all achieve relatively similar results as 1 epoch is sufficient for training and gains are marginal afterwards. 

<img width="982" height="582" alt="summary" src="https://github.com/user-attachments/assets/1c4213e5-583f-4013-b475-4b1a68c741c7" />

The poorer performance of NCA + KNN can be explained by only 1000 neighbors being used due to it being time consuming. A higher number of neighbors tends to increase AUC so if that were to be increased a similar performance might be achieved. The embedding dimension could also be increased from 8 to achieve a higher performance result at the cost of time.

Adding skip connections and batch-norm is also shown to achieve slightly worse results compared to the default MLP. 

## Citations
[1] David Holzmüller, Léo Grinsztajn, & Ingo Steinwart. (2025). Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data.


