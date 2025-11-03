import pandas as pd # type: ignore
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.ensemble import GradientBoostingRegressor

matplotlib.use("Agg")

def visualize_model(model, X, y):
    
    X_vals = np.sort(X.values.flatten()).reshape(-1, 1)
    y_pred = model.predict(X_vals)

    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, color='blue', label='Actual deltas', alpha=0.6)
    plt.plot(X_vals, y_pred, color='black', linewidth=2, label='Predicted trend')

    plt.xlabel('Qualifying Position')
    plt.ylabel('Delta')
    plt.title('Delta VS Qualifying Position')
    plt.legend()
    plt.grid(True)

    plt.savefig("f1_prediction_plot.png", dpi=300, bbox_inches='tight')

def read_clean_data():

    print("Reading data...")

    races = pd.read_csv("dataset/races.csv")
    results = pd.read_csv("dataset/results.csv")
    drivers = pd.read_csv("dataset/drivers.csv")
    circuits = pd.read_csv("dataset/circuits.csv")

    def convert_finish(pos):
        pos = str(pos)
        if pos.isnumeric():
            return int(pos)
        else:
            return 21

    mass_df = results.merge(races[['raceId','circuitId']], on='raceId', how='left')

    start_pos = mass_df["grid"].astype(int)
    finish_pos = mass_df["position"].apply(convert_finish)
    circuitIds = mass_df['circuitId'].astype(int)

    filtered_df = pd.DataFrame({
        'driver_id': mass_df['driverId'],
        'circuit_id': circuitIds,
        'qualify_pos': start_pos,
        'finish_pos': finish_pos,
    })

    return filtered_df, drivers, circuits


def convert_id(driver_name, circuit_name, drivers, circuits):

    print("Converting to ids...")

    drivers['driverId'] = drivers["driverId"].astype(int)
    circuits['circuitId'] = circuits['circuitId'].astype(int)

    driver_id = drivers.loc[drivers['driverRef'] == driver_name, 'driverId'].values[0]
    circuit_id = circuits.loc[circuits['circuitRef'] == circuit_name, 'circuitId'].values[0]

    return driver_id, circuit_id


def personalize_data(driver_id, circuit_id, filtered_df):

    print("Personalizing...")

    user_df = filtered_df[(filtered_df['driver_id'] == driver_id) & (filtered_df['circuit_id'] == circuit_id)]

    return user_df

def find_deltas(user_df):

    deltas = user_df['finish_pos'] - user_df['qualify_pos']

    return deltas

def forecast(X,y, qual):

    f1_model = GradientBoostingRegressor()
    f1_model.fit(X,y)

    pred = f1_model.predict(pd.DataFrame([[qual]], columns=["qualify_pos"]))

    visualize_model(f1_model, X, y)

    return float(pred.item())

def validate_driver(driver_name, driverRefs):
    if driver_name.lower() not in driverRefs:
        raise ValueError(f"Invalid driver name: {driver_name}")
    return driver_name.lower()

def validate_circuit(circuit_name, circuitRefs):
    if circuit_name.lower() not in circuitRefs:
        raise ValueError(f"Invalid circuit name: {circuit_name}")
    return circuit_name.lower()

def validate_qual_pos(qual_pos):
    if qual_pos <= 0 or qual_pos > 20:
        raise ValueError(f"Invalid qualifying position: {qual_pos}")
    return qual_pos

def main():

    filtered_df, drivers, circuits = read_clean_data()
    print("Data read and processed!")


    driverRefs = drivers['driverRef'].tolist()
    circuitRefs = circuits['circuitRef'].tolist()

    while True:
        try:
            driver_name = validate_driver(input("input driver name: "), driverRefs)
            circuit_name = validate_circuit(input("circuit name: "), circuitRefs)
            qual_pos = validate_qual_pos(float(input("qualifying: ")))
            break
        except ValueError as e:
            print(e)

    driver_id, circuit_id = convert_id(driver_name, circuit_name, drivers, circuits)
    print("Conversion done!")

    user_df = personalize_data(driver_id, circuit_id, filtered_df)
    print("Personalization done!")

    if user_df.empty:
        print("No data found for that driver at this circuit...")
        return
    
    prediction = forecast(user_df[['qualify_pos']], find_deltas(user_df), qual_pos)
    final_pos = qual_pos + prediction
    
    print("The predicted position is:", round(final_pos))

if __name__ == "__main__":
    main()