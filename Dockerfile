# Runtime environment for the project: Python 3.10 + PyTorch (CPU) + CityFlow.
# CityFlow builds only on Linux, so everything (training, evaluation, demo)
# runs inside this image. The project folder is not copied in: run.sh /
# run.ps1 mount it at /workspace, so code edits need no rebuild.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Fixed hash seed: set iteration order over vehicle IDs depends on it, and
    # that order changes floating-point sums. Without it two evaluations of
    # the same checkpoint can differ by a few seconds of travel time.
    PYTHONHASHSEED=0

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake python3 python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3 /usr/bin/python

RUN pip3 install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# CityFlow simulation engine, built from the git submodule (upstream engine,
# unmodified; only the web viewer is patched, see tools/cityflow-viewer-patch).
COPY CityFlow /opt/CityFlow
RUN pip3 install --no-cache-dir /opt/CityFlow \
    && python3 -c "import cityflow"

WORKDIR /workspace
CMD ["/bin/bash"]
