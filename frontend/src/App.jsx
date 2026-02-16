import React, { useState } from 'react';
import axios from 'axios';
import ImageUpload from './components/ImageUpload';
import ProductSelection from './components/ProductSelection';
import QualityCheck from './components/QualityCheck';
import EnhanceImage from './components/EnhanceImage';
import AttributesForm from './components/AttributesForm';
import ListingPreview from './components/ListingPreview';
import Spinner from './components/ui/Spinner';

function App() {
  const [step, setStep] = useState('upload');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Data State
  const [image, setImage] = useState(null);
  const [originalImage, setOriginalImage] = useState(null);
  const [products, setProducts] = useState([]);
  const [selectedProduct, setSelectedProduct] = useState(null);
  const [qualityIssues, setQualityIssues] = useState([]);
  const [enhancedImage, setEnhancedImage] = useState(null);
  const [criticalQuestions, setCriticalQuestions] = useState([]);
  const [skuQuestions, setSkuQuestions] = useState([]);
  const [listing, setListing] = useState(null);
  const [catalogImages, setCatalogImages] = useState([]);

  // --- Handlers ---

  const handleImageUpload = async (imageData) => {
    setImage(imageData);
    setOriginalImage(imageData);
    setLoading(true);
    setError(null);

    try {
      const response = await axios.post('/api/identify', { image_base64: imageData });
      setProducts(response.data.products);

      if (response.data.products.length === 0) {
        setError("No products found. Please try another image.");
        setStep('upload');
      } else if (response.data.products.length === 1) {
        setSelectedProduct(response.data.products[0]);
        // Proceed to quality check directly
        await checkQuality(imageData);
      } else {
        setStep('select');
      }
    } catch (err) {
      console.error(err);
      setError("Failed to identify products.");
      setStep('upload');
    } finally {
      setLoading(false);
    }
  };

  const handleProductSelection = async (selectedList) => {
    // For simplicity, handle single selection flow first or batch?
    // The prompt implies "process selected". Let's assume single selection or handle first.
    // The original app supports batch, but for React MVP let's do single.
    const product = selectedList[0];
    setSelectedProduct(product);

    setLoading(true);
    try {
        // Extract product if multiple
        if (products.length > 1) {
             const response = await axios.post('/api/extract', {
                image_base64: originalImage,
                product_name: product.product_name
            });
            setImage(response.data.image_base64);
            await checkQuality(response.data.image_base64);
        } else {
            await checkQuality(image);
        }
    } catch (err) {
        setError("Failed to process selection.");
    } finally {
        setLoading(false);
    }
  };

  const checkQuality = async (imgData) => {
    try {
        const response = await axios.post('/api/quality-check', { image_base64: imgData });
        setQualityIssues(response.data.issues);
        setStep('check');
    } catch (err) {
        setError("Quality check failed.");
    }
  };

  const handleEnhance = async () => {
    setLoading(true);
    try {
        const response = await axios.post('/api/enhance', {
            image_base64: image,
            issues: qualityIssues
        });
        setEnhancedImage(response.data.image_base64);
        setStep('enhance');
    } catch (err) {
        setError("Enhancement failed.");
    } finally {
        setLoading(false);
    }
  };

  const handleEnhanceConfirm = (finalImage) => {
    setImage(finalImage);
    proceedToAttributes(finalImage);
  };

  const handleProceed = () => {
    proceedToAttributes(image);
  };

  const proceedToAttributes = async (currentImage) => {
    setLoading(true);
    setStep('attributes'); // Show spinner while loading questions

    try {
        if (selectedProduct.is_branded) {
             // Branded Flow: Get SKU Questions or Model prompt (Simplified: Just SKU questions for MVP)
             const response = await axios.post('/api/sku-questions', {
                 brand_name: selectedProduct.brand_name,
                 product_name: selectedProduct.product_name,
                 image_base64: currentImage
             });
             setSkuQuestions(response.data.questions);
             setCriticalQuestions([]); // Clear generic questions
        } else {
             // Generic Flow
             const response = await axios.post('/api/generate-questions', {
                 product_name: selectedProduct.product_name,
                 image_base64: currentImage
             });
             setCriticalQuestions(response.data.questions);
             setSkuQuestions([]);
        }
    } catch (err) {
        setError("Failed to generate questions.");
    } finally {
        setLoading(false);
    }
  };

  const handleAttributesSubmit = async (specs, customization) => {
      setLoading(true);
      try {
          // 1. Generate Listing
          const response = await axios.post('/api/generate-listing', {
              product_name: selectedProduct.product_name,
              brand_name: selectedProduct.brand_name,
              specs_input: specs,
              customization_details: customization,
              image_base64: image
          });
          setListing(response.data);

          // 2. Generate Catalog Images
          const imgResponse = await axios.post('/api/generate-catalog-images', {
              product_name: response.data.product_name,
              specifications: response.data.specifications,
              image_base64: image
          });
          setCatalogImages([image, ...imgResponse.data.images]);

          setStep('listing');
      } catch (err) {
          setError("Failed to generate listing.");
      } finally {
          setLoading(false);
      }
  };

  const handleRestart = () => {
      setStep('upload');
      setImage(null);
      setListing(null);
      setError(null);
  };

  const handleRotate = async (img) => {
       const res = await axios.post('/api/rotate-image', { image_base64: img });
       return res.data.image_base64;
  }

  // --- Render ---

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900 font-sans">
      {/* Header */}
      <header className="bg-white shadow-sm sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center">
            <span className="text-xl font-bold text-blue-600">AI Cataloguer</span>
          </div>
          <div className="text-sm text-gray-500">
             {step !== 'upload' && `Step: ${step.replace('_', ' ').toUpperCase()}`}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {error && (
            <div className="mb-4 p-4 bg-red-100 border border-red-400 text-red-700 rounded relative">
                <strong className="font-bold">Error: </strong>
                <span className="block sm:inline">{error}</span>
                <span className="absolute top-0 bottom-0 right-0 px-4 py-3" onClick={() => setError(null)}>
                    <svg className="fill-current h-6 w-6 text-red-500" role="button" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><title>Close</title><path d="M14.348 14.849a1.2 1.2 0 0 1-1.697 0L10 11.819l-2.651 3.029a1.2 1.2 0 1 1-1.697-1.697l2.758-3.15-2.759-3.152a1.2 1.2 0 1 1 1.697-1.697L10 8.183l2.651-3.031a1.2 1.2 0 1 1 1.697 1.697l-2.758 3.152 2.758 3.15a1.2 1.2 0 0 1 0 1.698z"/></svg>
                </span>
            </div>
        )}

        {loading ? (
            <div className="flex flex-col items-center justify-center h-64 space-y-4">
                <Spinner size={48} />
                <p className="text-gray-500 animate-pulse">Processing... This may take a moment.</p>
            </div>
        ) : (
            <>
                {step === 'upload' && <ImageUpload onImageUpload={handleImageUpload} />}

                {step === 'select' && (
                    <ProductSelection
                        products={products}
                        onProductsSelected={handleProductSelection}
                        onNotFound={handleRestart}
                    />
                )}

                {step === 'check' && (
                    <QualityCheck
                        issues={qualityIssues}
                        onEnhance={handleEnhance}
                        onProceed={handleProceed}
                        onUploadNew={handleRestart}
                    />
                )}

                {step === 'enhance' && (
                    <EnhanceImage
                        originalImage={image}
                        enhancedImage={enhancedImage}
                        onConfirm={handleEnhanceConfirm}
                        onRetake={() => setStep('check')} // Go back to check
                        onRotate={handleRotate}
                    />
                )}

                {step === 'attributes' && (
                    <AttributesForm
                        questions={criticalQuestions}
                        skuQuestions={skuQuestions}
                        isBrandedFlow={selectedProduct?.is_branded}
                        onQuestionsSubmit={(specs) => handleAttributesSubmit(specs, null)} // Pass null for customization to allow separate step?
                        // Actually AttributesForm handles customization internally and calls final submit
                        onSkuSubmit={(specs) => handleAttributesSubmit(specs, null)}
                        onCustomizationSubmit={(customization) => {
                             // Wait, AttributesForm calls onQuestionsSubmit OR onSkuSubmit first?
                             // No, AttributesForm logic:
                             // 1. Critical/SKU submit -> sets internal step to customization
                             // 2. Customization submit -> calls onCustomizationSubmit
                             // We need to store specs first.
                             // Let's refactor handleAttributesSubmit to accept (specs, customization)
                             // and update AttributesForm to pass specs up?
                             // Or better: store specs in state here when form step 1 completes?
                             // Simplify: AttributesForm handles the multi-step flow and calls ONE onComplete prop with all data.
                             console.log("Customization submitted:", customization);
                        }}
                    />
                )}

                {step === 'listing' && listing && (
                    <ListingPreview
                        listing={listing}
                        images={catalogImages}
                        onRestart={handleRestart}
                    />
                )}
            </>
        )}
      </main>
    </div>
  );
}

// I need to patch AttributesForm usage in App.jsx because logic inside AttributesForm was slightly disconnected.
// I'll rewrite AttributesForm component props to handle the flow correctly.
// Let's modify App.jsx logic for AttributesForm:
/*
   <AttributesForm
       ...
       onComplete={(specs, customization) => handleAttributesSubmit(specs, customization)}
   />
*/

export default App;
