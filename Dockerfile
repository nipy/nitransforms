# Ubuntu 22.04 LTS - Jammy
ARG BASE_IMAGE=ubuntu:jammy-20250730

#
# Build the pixi environment
#
FROM ghcr.io/prefix-dev/pixi:0.85.0 AS build
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    ca-certificates \
                    git && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
# Run post-link scripts during install, but use global to keep out of source tree
RUN pixi config set --global run-post-link-scripts insecure

# Install dependencies before the package itself to leverage caching
RUN mkdir /app
COPY pixi.lock pyproject.toml /app/
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e dev --frozen --skip nitransforms
# Note that PATH gets hard-coded. Remove it and re-apply in final image
RUN pixi shell-hook -e dev --as-is | grep -v PATH > /shell-hook.sh

# Finally, install the package (editable, with .git so setuptools_scm finds the version)
COPY . /app
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e dev --frozen

#
# Main stage
#
FROM ${BASE_IMAGE} AS nitransforms

# Configure apt
ENV DEBIAN_FRONTEND="noninteractive" \
    LANG="en_US.UTF-8" \
    LC_ALL="en_US.UTF-8"

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libexpat1 \
        libgomp1 \
        && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Install FreeSurfer and AFNI bins from images
COPY --from=freesurfer/freesurfer:7.4.1 \
    /usr/local/freesurfer/bin/mri_vol2vol \
    /usr/local/freesurfer/bin/
COPY --from=afni/afni_make_build:AFNI_25.2.09 \
    /opt/afni/install/libf2c.so \
    /opt/afni/install/libmri.so \
    /usr/local/lib/
COPY --from=afni/afni_make_build:AFNI_25.2.09 \
    /opt/afni/install/3dAllineate \
    /opt/afni/install/3dNwarpApply \
    /opt/afni/install/3dWarp \
    /opt/afni/install/3drefit \
    /opt/afni/install/3dvolreg \
    /usr/local/bin/

# Simulate SetUpFreeSurfer.sh
ENV OS="Linux" \
    FS_OVERRIDE=0 \
    FIX_VERTEX_AREA="" \
    FSF_OUTPUT_FORMAT="nii.gz" \
    FREESURFER_HOME="/usr/local/freesurfer"
ENV SUBJECTS_DIR="$FREESURFER_HOME/subjects" \
    FUNCTIONALS_DIR="$FREESURFER_HOME/sessions" \
    LOCAL_DIR="$FREESURFER_HOME/local" \
    PATH="$FREESURFER_HOME/bin:$PATH"

# AFNI config
ENV AFNI_IMSAVE_WARNINGS="NO"

# Create a shared $HOME directory
RUN useradd -m -s /bin/bash -G users neuro
WORKDIR /home/neuro
ENV HOME="/home/neuro"

COPY --link --from=build /app/.pixi/envs/dev /app/.pixi/envs/dev
# The editable install maps nitransforms to /app/nitransforms
COPY --link --from=build /app/nitransforms /app/nitransforms
COPY --link --from=build /shell-hook.sh /shell-hook.sh
RUN cat /shell-hook.sh >> $HOME/.bashrc
ENV PATH="/app/.pixi/envs/dev/bin:$PATH"

# FSL environment
ENV LANG="C.UTF-8" \
    LC_ALL="C.UTF-8" \
    PYTHONNOUSERSITE=1 \
    FSLDIR="/app/.pixi/envs/dev" \
    FSLOUTPUTTYPE="NIFTI_GZ" \
    FSLMULTIFILEQUIT="TRUE" \
    FSLLOCKDIR="" \
    FSLMACHINELIST="" \
    FSLREMOTECALL="" \
    FSLGECUDAQ="cuda.q"

RUN ldconfig
WORKDIR /tmp/

ARG BUILD_DATE
ARG VCS_REF
ARG VERSION
LABEL org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.name="nitransforms" \
      org.label-schema.vcs-url="https://github.com/nipy/nitransforms" \
      org.label-schema.version=$VERSION \
      org.label-schema.schema-version="1.0"
