@echo off
echo Starting Image Clearing Web App...
echo.

python app.py --checkpoint checkpoints/best.pth

pause
