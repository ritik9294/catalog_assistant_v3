import React, { useState, useRef } from 'react';
import { Upload, Camera, FileImage } from 'lucide-react';
import Button from './ui/Button';

const ImageUpload = ({ onImageUpload }) => {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);
  const cameraInputRef = useRef(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      processFile(file);
    }
  };

  const processFile = (file) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      onImageUpload(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      processFile(file);
    }
  };

  return (
    <div className="flex flex-col items-center justify-center space-y-6 w-full max-w-2xl mx-auto p-8">
      <div className="text-center space-y-2">
        <h2 className="text-3xl font-bold text-gray-900">AI Cataloguing Assistant</h2>
        <p className="text-gray-500">Upload a product image or take a photo to get started.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full">
        {/* File Upload Area */}
        <div
          className={`
            border-2 border-dashed rounded-xl p-8 flex flex-col items-center justify-center cursor-pointer transition-colors
            ${isDragging ? 'border-blue-500 bg-blue-50' : 'border-gray-300 hover:border-blue-400 hover:bg-gray-50'}
          `}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current.click()}
        >
          <input
            type="file"
            ref={fileInputRef}
            className="hidden"
            accept="image/*"
            onChange={handleFileChange}
          />
          <div className="p-4 bg-blue-100 rounded-full mb-4 text-blue-600">
            <Upload size={32} />
          </div>
          <p className="font-semibold text-gray-700">Click to Upload</p>
          <p className="text-sm text-gray-500 mt-1">or drag and drop here</p>
        </div>

        {/* Camera Button (Mobile Friendly) */}
        <div
          className="border-2 border-dashed border-gray-300 rounded-xl p-8 flex flex-col items-center justify-center cursor-pointer hover:border-green-400 hover:bg-green-50 transition-colors"
          onClick={() => cameraInputRef.current.click()}
        >
           <input
            type="file"
            ref={cameraInputRef}
            className="hidden"
            accept="image/*"
            capture="environment"
            onChange={handleFileChange}
          />
          <div className="p-4 bg-green-100 rounded-full mb-4 text-green-600">
            <Camera size={32} />
          </div>
          <p className="font-semibold text-gray-700">Take a Photo</p>
          <p className="text-sm text-gray-500 mt-1">Use your device camera</p>
        </div>
      </div>

      <p className="text-xs text-gray-400 text-center max-w-md">
        Supported formats: JPG, PNG, WEBP.
        <br/>
        For best results, use a clear image with good lighting.
      </p>
    </div>
  );
};

export default ImageUpload;
