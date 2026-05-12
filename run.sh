#!/bin/bash
# CAFE Maneuvers — Training Launch Script
# Authors: Hamza Irshad, Wassi Haider Kabir, Ashraf Fatima
#
# Usage:
#   bash run.sh 1   -> Train on free-flow traffic (low density)
#   bash run.sh 2   -> Train on congested traffic (high density)
#   bash run.sh 3   -> Train on normal traffic (moderate density)

GREEN='\033[0;32m'
CYAN='\033[0;36m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting CAFE Maneuvers training...${NC}"
echo

case $1 in
1)
  echo -e "${CYAN}[Scenario 1] Training on sumo/free (free-flow traffic)...${NC}"
  python train.py sumo/free
  ;;
2)
  echo -e "${CYAN}[Scenario 2] Training on sumo/congested (high-density traffic)...${NC}"
  python train.py sumo/congested
  ;;
3)
  echo -e "${CYAN}[Scenario 3] Training on sumo/normal (moderate-density traffic)...${NC}"
  python train.py sumo/normal
  ;;
*)
  echo -e "${RED}Invalid argument. Usage: bash run.sh [1|2|3]${NC}"
  echo -e "  1 = free-flow | 2 = congested | 3 = normal"
  exit 1
  ;;
esac

echo
echo -e "${GREEN}Training complete.${NC}"
