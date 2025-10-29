from flask import Flask, request, jsonify
import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    symbol = data.get('symbol', 'TSLA')
    model_type = data.get('model', 'lr')
    days = data.get('days', 7)

    # Download data
    df = yf.download(symbol, period='5y', interval='1d')
    df = df.dropna()
    # Feature engineering (example)
    df['MA5'] = df['Close'].rolling(5).mean()
    df = df.dropna()

    # Model preparation and training (example)
    X = pd.DataFrame({
        'MA5': df['MA5'],
        'Volume': df['Volume']
    })
    y = df['Close']

    if model_type=='lr':
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100)

    model.fit(X, y)
    last_features = X.tail(1)
    future_pred = []
    for _ in range(days):
        pred = model.predict(last_features)[0]
        future_pred.append(pred)
        last_features = pd.DataFrame({'MA5':[pred], 'Volume':[last_features['Volume'].values[0]]})

    return jsonify({
        'predictions': future_pred,
        'current': y.values[-1]
    })

@app.route('/api/cluster', methods=['POST'])
def cluster():
    data = request.json
    symbol = data.get('symbol', 'TSLA')
    clusters = data.get('clusters', 3)

    df = yf.download(symbol, period='5y', interval='1d')
    df = df.dropna()
    features = df[['Open','High','Low','Close','Volume']]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    km = KMeans(n_clusters=clusters)
    labels = km.fit_predict(scaled)
    df['cluster'] = labels

    clusters_data = []
    for i in range(clusters):
        group = df[df['cluster']==i]
        clusters_data.append({
            'cluster': int(i),
            'count': len(group),
            'mean_close': group['Close'].mean()
        })

    return jsonify({'clusters': clusters_data})

if __name__ == '__main__':
    app.run(debug=True)
