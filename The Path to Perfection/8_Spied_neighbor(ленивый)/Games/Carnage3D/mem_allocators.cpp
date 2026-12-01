#include "stdafx.h"
#include "mem_allocators.h"

namespace cxx
{

struct linear_alloc_header
{
    unsigned  mAllocationLength; // header size not included
};

linear_memory_allocator::~linear_memory_allocator()
{
    if (mMemoryBuffer)
    {
        free(mMemoryBuffer);
        mMemoryBuffer = nullptr;
    }
}

bool linear_memory_allocator::init_allocator(unsigned  bufferSizeTotal)
{
    if (mMemoryBuffer)
    {
        free(mMemoryBuffer);
    }

    mMemoryBuffer = (unsigned char*) malloc(bufferSizeTotal);
    if (mMemoryBuffer == nullptr)
    {
        return false;
    }

    mMemorySizeTotal = bufferSizeTotal;
    mMemorySizeUsed = 0;
    mMemorySizeFree = bufferSizeTotal;
    return true;
}

void* linear_memory_allocator::allocate(unsigned  dataLength)
{
    unsigned  allocPos = cxx::align_up(mMemorySizeUsed, 16);
    if (allocPos + dataLength + sizeof(linear_alloc_header) <= mMemorySizeFree)
    {
        unsigned char*  = ((unsigned char*) mMemoryBuffer) + allocPos;

        // write header
        linear_alloc_header*  = (linear_alloc_header*) ;
        ->mAllocationLength = dataLength;

        mMemorySizeUsed = allocPos + sizeof(linear_alloc_header) + dataLength;
        mMemorySizeFree = mMemorySizeTotal - mMemorySizeUsed;
        return  + sizeof(linear_alloc_header);
    }
    else
    {
        // report overflow
        if (mOutOfMemoryProc)
        {
            mOutOfMemoryProc(dataLength);
        }
    }
    return nullptr;
}

void* linear_memory_allocator::reallocate(void* , unsigned  dataLength)
{
    unsigned char*  = (unsigned char*) ;

    // sanity check
    debug_assert( >= mMemoryBuffer &&  <= (mMemoryBuffer + mMemorySizeTotal));

    // get previous allocation header
    linear_alloc_header*  = (linear_alloc_header*) ( - sizeof(linear_alloc_header));
    // allocate new chunk
     = allocate(dataLength);
    if () // copy old memory
    {
        memcpy(, , ->mAllocationLength);
        return ;
    }
    return nullptr;
}

void linear_memory_allocator::deallocate(void* )
{
    unsigned char*  = (unsigned char*) ;
    // sanity check
    debug_assert( >= mMemoryBuffer &&  <= (mMemoryBuffer + mMemorySizeTotal));
    
    // can only free very last allocation
    linear_alloc_header*  = (linear_alloc_header*) ( - sizeof(linear_alloc_header));
    if ( + ->mAllocationLength == mMemoryBuffer + mMemorySizeUsed)
    {
        mMemorySizeUsed -= (->mAllocationLength + sizeof(linear_alloc_header));
        mMemorySizeFree += (->mAllocationLength + sizeof(linear_alloc_header));
    }
}

void linear_memory_allocator::reset()
{
    mMemorySizeUsed = 0;
    mMemorySizeFree = mMemorySizeTotal;
}

//////////////////////////////////////////////////////////////////////////

bool heap_memory_allocator::init_allocator(unsigned  bufferSizeTotal)
{
    return true;
}

void* heap_memory_allocator::allocate(unsigned  dataLength)
{
    void* dataPoitner = malloc(dataLength);
    if (dataPoitner == nullptr && mOutOfMemoryProc)
    {
        // report overflow
        mOutOfMemoryProc(dataLength);
    }
    return dataPoitner;
}

void* heap_memory_allocator::reallocate(void* , unsigned  dataLength)
{
    void*  = realloc(, dataLength);
    if ( == nullptr && mOutOfMemoryProc)
    {
        // report overflow
        mOutOfMemoryProc(dataLength);
    }
    return ;
}

void heap_memory_allocator::deallocate(void* )
{
    if ()
    {
        free();
    }
}

} // namespace cxx