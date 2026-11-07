import lightgbm as lgb

def train_lightgbm_model(X_train,Y_train,metric="mse",lr=0.01,num_leaves=10,max_d=4,min_data=300,num_rounds=200,seed=15):
    lightgbm_data = lgb.Dataset(X_train, label=Y_train)

    params = {
        "objective": "regression",
        "metric": metric, #"mse"
        "learning_rate": lr, #0.01
        "num_leaves": num_leaves, #20
        "max_depth": max_d, #3
        "min_data_in_leaf": min_data, #200
        "seed": seed,
        'verbosity': -1,
    }

    # callbacks = [lgb.early_stopping(stopping_rounds=100, verbose=True)]

    model = lgb.train(
        params,
        lightgbm_data,
        num_boost_round=num_rounds,           # 100
        # valid_sets=[train_data, valid_data], # 同時監控訓練集與測試集的 Loss
        # callbacks=callbacks
    )

    return model