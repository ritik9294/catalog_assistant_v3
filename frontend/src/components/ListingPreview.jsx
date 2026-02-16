import React, { useState } from 'react';
import Button from './ui/Button';
import Card from './ui/Card';
import Input from './ui/Input';
import { Download, Copy, Edit2, Save, X } from 'lucide-react';

const ListingPreview = ({ listing, images, onRestart }) => {
  const [isEditing, setIsEditing] = useState(false);
  const [editedListing, setEditedListing] = useState(listing);
  const [activeImageIdx, setActiveImageIdx] = useState(0);

  const handleCopy = (text) => {
    navigator.clipboard.writeText(text);
    // Could show toast here
  };

  const handleSave = () => {
    // In a real app, this would verify inputs
    setIsEditing(false);
    // potentially notify parent
  };

  const handleSpecChange = (idx, field, value) => {
    const newSpecs = [...editedListing.specifications];
    newSpecs[idx] = { ...newSpecs[idx], [field]: value };
    setEditedListing({ ...editedListing, specifications: newSpecs });
  };

  const handlePriceChange = (idx, field, value) => {
    const newPricing = [...editedListing.pricing];
    newPricing[idx] = { ...newPricing[idx], [field]: value };
    setEditedListing({ ...editedListing, pricing: newPricing });
  };

  return (
    <div className="max-w-6xl mx-auto pb-12">
      <div className="flex justify-between items-center mb-6">
        <h1 className="text-3xl font-bold text-gray-900">Final Product Listing</h1>
        <div className="space-x-4">
            <Button variant="secondary" onClick={onRestart}>Start Over</Button>
            {/* Download functionality would go here, creating a Blob/Zip */}
             <Button>
                <Download className="w-4 h-4 mr-2 inline" />
                Download Assets
             </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">

        {/* Left Column: Images */}
        <div className="lg:col-span-1 space-y-4">
            <Card className="p-2">
                <div className="aspect-square bg-gray-100 rounded-lg overflow-hidden relative">
                     <img
                        src={`data:image/png;base64,${images[activeImageIdx]}`}
                        className="w-full h-full object-contain"
                        alt="Product"
                     />
                </div>
            </Card>
            <div className="grid grid-cols-4 gap-2">
                {images.map((img, idx) => (
                    <button
                        key={idx}
                        onClick={() => setActiveImageIdx(idx)}
                        className={`border-2 rounded-lg overflow-hidden aspect-square ${activeImageIdx === idx ? 'border-blue-500' : 'border-transparent'}`}
                    >
                        <img src={`data:image/png;base64,${img}`} className="w-full h-full object-cover" />
                    </button>
                ))}
            </div>
        </div>

        {/* Right Column: Listing Data */}
        <div className="lg:col-span-2 space-y-6">
            <Card>
                <div className="flex justify-between items-start mb-4">
                    <div className="flex-1">
                        {isEditing ? (
                            <Input
                                label="Product Name"
                                value={editedListing.product_name}
                                onChange={(e) => setEditedListing({...editedListing, product_name: e.target.value})}
                                className="mb-2"
                            />
                        ) : (
                            <h2 className="text-2xl font-bold text-gray-900">{editedListing.product_name}</h2>
                        )}
                        <p className="text-sm text-gray-500 font-mono mt-1">
                            Keyword: {isEditing ? (
                                <input
                                    className="border rounded px-1"
                                    value={editedListing.primary_keyword}
                                    onChange={(e) => setEditedListing({...editedListing, primary_keyword: e.target.value})}
                                />
                            ) : editedListing.primary_keyword}
                        </p>
                    </div>
                    <div className="flex gap-2">
                         {!isEditing ? (
                             <>
                                <button onClick={() => handleCopy(editedListing.product_name)} className="text-gray-400 hover:text-blue-600 p-1"><Copy size={18}/></button>
                                <Button variant="ghost" onClick={() => setIsEditing(true)}><Edit2 size={18}/></Button>
                             </>
                         ) : (
                             <>
                                <Button variant="ghost" onClick={() => setIsEditing(false)}><X size={18}/></Button>
                                <Button onClick={handleSave}><Save size={18}/></Button>
                             </>
                         )}
                    </div>
                </div>

                <hr className="my-4"/>

                <div className="mb-6">
                    <div className="flex justify-between items-center mb-2">
                        <h3 className="font-semibold text-gray-800">Specifications</h3>
                         {!isEditing && <button onClick={() => handleCopy(JSON.stringify(editedListing.specifications))} className="text-gray-400 hover:text-blue-600 p-1"><Copy size={16}/></button>}
                    </div>
                    <div className="bg-gray-50 rounded-lg p-4 space-y-2">
                        {editedListing.specifications.map((spec, i) => (
                            <div key={i} className="flex justify-between text-sm">
                                {isEditing ? (
                                    <>
                                        <input className="border rounded px-2 py-1 w-1/3" value={spec.attribute} onChange={(e) => handleSpecChange(i, 'attribute', e.target.value)} />
                                        <input className="border rounded px-2 py-1 w-1/2" value={spec.value} onChange={(e) => handleSpecChange(i, 'value', e.target.value)} />
                                    </>
                                ) : (
                                    <>
                                        <span className="font-medium text-gray-700">{spec.attribute}</span>
                                        <span className="text-gray-600">{spec.value}</span>
                                    </>
                                )}
                            </div>
                        ))}
                    </div>
                </div>

                <div className="mb-6">
                     <div className="flex justify-between items-center mb-2">
                        <h3 className="font-semibold text-gray-800">Description</h3>
                         {!isEditing && <button onClick={() => handleCopy(editedListing.description)} className="text-gray-400 hover:text-blue-600 p-1"><Copy size={16}/></button>}
                    </div>
                    {isEditing ? (
                        <textarea
                            className="w-full border rounded-md p-3 h-32"
                            value={editedListing.description}
                            onChange={(e) => setEditedListing({...editedListing, description: e.target.value})}
                        />
                    ) : (
                        <p className="text-gray-600 leading-relaxed text-sm">
                            {editedListing.description}
                        </p>
                    )}
                </div>

                <div>
                    <h3 className="font-semibold text-gray-800 mb-2">Pricing Estimates</h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        {editedListing.pricing.map((price, i) => (
                            <div key={i} className="border rounded-lg p-3 bg-white shadow-sm">
                                 {isEditing ? (
                                    <div className="flex flex-col gap-2">
                                        <input className="border rounded px-2 py-1 text-sm font-medium" value={price.unit} onChange={(e) => handlePriceChange(i, 'unit', e.target.value)} />
                                        <input className="border rounded px-2 py-1 text-sm text-green-600" value={price.price_range} onChange={(e) => handlePriceChange(i, 'price_range', e.target.value)} />
                                    </div>
                                ) : (
                                    <>
                                        <div className="text-xs text-gray-500 uppercase font-bold">{price.unit}</div>
                                        <div className="text-lg font-semibold text-green-700">{price.price_range}</div>
                                    </>
                                )}
                            </div>
                        ))}
                    </div>
                </div>

            </Card>
        </div>
      </div>
    </div>
  );
};

export default ListingPreview;
