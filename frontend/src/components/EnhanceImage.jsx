import React, { useState } from 'react';
import Button from './ui/Button';
import Card from './ui/Card';
import { RotateCw, Check, X } from 'lucide-react';
import axios from 'axios'; // For rotation API call

const EnhanceImage = ({ originalImage, enhancedImage, onConfirm, onRetake, onRotate }) => {
  const [currentEnhancedImage, setCurrentEnhancedImage] = useState(enhancedImage);
  const [isRotating, setIsRotating] = useState(false);

  const handleRotate = async () => {
    setIsRotating(true);
    try {
        // We assume onRotate is passed from parent which calls the API
        // OR we can call API here. Let's rely on parent or just local state if we want to keep component pure.
        // But rotation needs backend (Pillow).
        // Let's call the passed prop which should return the new image.
        const newImage = await onRotate(currentEnhancedImage);
        if (newImage) {
            setCurrentEnhancedImage(newImage);
        }
    } catch (error) {
        console.error("Rotation failed", error);
    } finally {
        setIsRotating(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      <div className="text-center space-y-2">
        <h2 className="text-2xl font-bold text-gray-900">Review Enhancement</h2>
        <p className="text-gray-500">Compare the original and AI-enhanced images.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* Original */}
        <div className="space-y-3">
          <div className="font-semibold text-gray-700 text-center">Original</div>
          <div className="relative aspect-square bg-gray-100 rounded-lg overflow-hidden border border-gray-200">
            <img
              src={originalImage}
              alt="Original"
              className="w-full h-full object-contain"
            />
          </div>
        </div>

        {/* Enhanced */}
        <div className="space-y-3">
          <div className="font-semibold text-blue-700 text-center flex items-center justify-center gap-2">
            ✨ AI Enhanced
          </div>
          <div className="relative aspect-square bg-gray-100 rounded-lg overflow-hidden border-2 border-blue-200 shadow-sm group">
            <img
              src={currentEnhancedImage}
              alt="Enhanced"
              className={`w-full h-full object-contain transition-transform duration-300 ${isRotating ? 'opacity-50' : ''}`}
            />

            {/* Overlay Controls */}
            <div className="absolute bottom-4 right-4 opacity-0 group-hover:opacity-100 transition-opacity">
                <Button
                    variant="secondary"
                    className="p-2 rounded-full shadow-lg"
                    onClick={handleRotate}
                    disabled={isRotating}
                    title="Rotate 90°"
                >
                    <RotateCw size={20} className={isRotating ? "animate-spin" : ""} />
                </Button>
            </div>
          </div>
        </div>
      </div>

      <Card className="mt-8">
        <div className="flex flex-col sm:flex-row gap-4 justify-center items-center">
            <div className="flex-1 text-center sm:text-left">
                <p className="font-medium text-gray-900">Are you satisfied with the result?</p>
                <p className="text-sm text-gray-500">The enhanced image will be used for your catalog listing.</p>
            </div>
            <div className="flex gap-3 w-full sm:w-auto">
                <Button
                    variant="secondary"
                    onClick={onRetake}
                    className="flex-1 sm:flex-none justify-center"
                >
                    <X size={18} className="mr-2"/>
                    Discard
                </Button>
                <Button
                    onClick={() => onConfirm(currentEnhancedImage)}
                    className="flex-1 sm:flex-none justify-center"
                >
                    <Check size={18} className="mr-2"/>
                    Use Enhanced
                </Button>
            </div>
        </div>
      </Card>
    </div>
  );
};

export default EnhanceImage;
