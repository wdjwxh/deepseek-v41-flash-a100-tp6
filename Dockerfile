FROM lazymio/vllm-backport@sha256:88f40761437147885f70d7c62b7abbf35b4eba8e73f3b450cf7a8b63dcc1d1d1

COPY patches/*.py /tmp/tp6/
RUN python3 /tmp/tp6/patch_image.py \
    && python3 /tmp/tp6/patch_scheduler.py \
    && rm /tmp/tp6/*.py \
    && rmdir /tmp/tp6
