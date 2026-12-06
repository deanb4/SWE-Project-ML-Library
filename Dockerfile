# Builds the whole app into one image: the website, the C++ model as a Linux shared library,
# and the Python server that serves both. Fly.io builds and runs this on `fly deploy`.

# 1. The website: `npm run build` turns web/ into plain HTML, JS and CSS in web/dist
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# 2. The C++ library: libcnn_api.so, the Linux version of cnn_api.dll
FROM python:3.13-slim AS cpp
RUN apt-get update && apt-get install -y --no-install-recommends g++ make cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY include/ include/
COPY src/ src/
COPY examples/ examples/
COPY tests/ tests/
COPY app/cnn_api.cpp app/
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --target cnn_api -j 4

# 3. What actually runs: Python, the server, the model and the website
FROM python:3.13-slim
WORKDIR /srv
COPY app/requirements.txt app/
RUN pip install --no-cache-dir -r app/requirements.txt
COPY --from=cpp /src/build/libcnn_api.so build/
COPY cnn.bin ./
COPY app/server.py app/digit_model.py app/
COPY --from=web /web/dist web/dist/
WORKDIR /srv/app
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
