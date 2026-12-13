cd ~/katacr-detector/data
git clone --depth 1 https://github.com/wty-yy/Clash-Royale-Detection-Dataset.git > ../logs/clone.log 2>&1
echo CLONE_DONE $? >> ../logs/clone.log
du -sh Clash-Royale-Detection-Dataset >> ../logs/clone.log
