#!/bin/bash
# env for crforge on this server
export SIM=$HOME/katacr-reproduction/sim
export JAVA_HOME=$SIM/jdk21
export PATH=$JAVA_HOME/bin:$PATH
export GRADLE_USER_HOME=$SIM/gradle-home
export CRFORGE_CACHE=$SIM/crforge-cache
export CRFORGE_INSTALL=$SIM/crforge/env/build/install/env
