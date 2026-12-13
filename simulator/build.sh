#!/bin/bash
source $HOME/katacr-reproduction/sim/env.sh
cd $SIM/crforge
date
./gradlew --no-daemon --console=plain :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn -Pcrforge.cache=$CRFORGE_CACHE -Porg.gradle.java.installations.auto-download=false -Porg.gradle.java.installations.paths=$JAVA_HOME
echo EXIT=$?
date
